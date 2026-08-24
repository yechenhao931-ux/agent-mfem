// case2 参考解几何: 0.1m 钢立方体, 内埋两个铜制发热块。
//
// 本文件是**独立于 agent-mfem 的 dsl/geo.py** 手写的 —— 参考解与被测系统共用代码会让
// 渲染器的 bug 在 mfem-agent 一侧抵消、却不在自由写码 agent 一侧抵消, 造成系统性偏袒。
//
// 用 OpenCASCADE 的布尔分裂来切出三个体, 而不是手工铺子块: 大盒被两个小盒 fragment 后
// 恰好得到 3 个体 (基体 + 两块), 且界面自动共形。分裂会重排实体编号, 所以物理组一律用
// **包围盒查询**绑定, 对编号免疫。
//
// 属性号约定 (本参考解自定, 不沿用 dsl/faces.py, 见 reference.md):
//   体: matrix=1  heater_a=2  heater_b=3
//   面: left=1  right=2  front=3  back=4  bottom=5  top=6
//       left/right = x 的 min/max, front/back = y, bottom/top = z
//
// 生成 (msh4.1 会被 MFEM 误解析, 必须 msh22):
//   gmsh block.geo -3 -format msh22 -o block.msh
//   gmsh block.geo -3 -format msh22 -setnumber lc 0.003 -o block.msh   // 加密

SetFactory("OpenCASCADE");

// 网格特征长度; 命令行 -setnumber lc <值> 可覆盖, 供自收敛研究扫参
If (!Exists(lc))
  lc = 0.004;
EndIf
Mesh.MeshSizeMin = lc;
Mesh.MeshSizeMax = lc;

// Box(tag) = {角点 x,y,z, 边长 dx,dy,dz}  —— 注意后三个是**边长**不是对角点
Box(1) = {0.00, 0.00, 0.00, 0.10, 0.10, 0.10};   // 基体外框
Box(2) = {0.02, 0.02, 0.02, 0.03, 0.03, 0.03};   // heater_a → [0.02,0.05]³
Box(3) = {0.06, 0.04, 0.05, 0.03, 0.04, 0.04};   // heater_b → x[0.06,0.09] y[0.04,0.08] z[0.05,0.09]

BooleanFragments{ Volume{1}; Delete; }{ Volume{2, 3}; Delete; }

// ---- 按包围盒认出两个发热块 ----------------------------------------------
// "In BoundingBox" 返回**完全落在**盒内的实体, 所以稍微放宽的紧包围盒只会命中该块本身,
// 不会命中充满整个域的基体。
e = 1e-6;
ha() = Volume In BoundingBox{0.02-e, 0.02-e, 0.02-e, 0.05+e, 0.05+e, 0.05+e};
hb() = Volume In BoundingBox{0.06-e, 0.04-e, 0.05-e, 0.09+e, 0.08+e, 0.09+e};

// ---- 基体 = 其余所有体 ----------------------------------------------------
// .geo 没有集合差运算, 只能显式筛。三个体, 循环代价可以忽略。
all() = Volume{:};
mat() = {};
For i In {0 : #all()-1}
  isheater = 0;
  For j In {0 : #ha()-1}
    If (ha(j) == all(i))
      isheater = 1;
    EndIf
  EndFor
  For j In {0 : #hb()-1}
    If (hb(j) == all(i))
      isheater = 1;
    EndIf
  EndFor
  If (isheater == 0)
    mat() += all(i);
  EndIf
EndFor

Physical Volume("matrix",   1) = {mat()};
Physical Volume("heater_a", 2) = {ha()};
Physical Volume("heater_b", 3) = {hb()};

// ---- 六个外表面 ----------------------------------------------------------
// 每个面查一个扁平的薄片包围盒。两块发热块都在内部、不与外表面相切, 所以每个面仍是一整片。
Physical Surface("left",   1) = { Surface In BoundingBox{0.0-e, 0.0-e, 0.0-e, 0.0+e, 0.1+e, 0.1+e} };
Physical Surface("right",  2) = { Surface In BoundingBox{0.1-e, 0.0-e, 0.0-e, 0.1+e, 0.1+e, 0.1+e} };
Physical Surface("front",  3) = { Surface In BoundingBox{0.0-e, 0.0-e, 0.0-e, 0.1+e, 0.0+e, 0.1+e} };
Physical Surface("back",   4) = { Surface In BoundingBox{0.0-e, 0.1-e, 0.0-e, 0.1+e, 0.1+e, 0.1+e} };
Physical Surface("bottom", 5) = { Surface In BoundingBox{0.0-e, 0.0-e, 0.0-e, 0.1+e, 0.1+e, 0.0+e} };
Physical Surface("top",    6) = { Surface In BoundingBox{0.0-e, 0.0-e, 0.1-e, 0.1+e, 0.1+e, 0.1+e} };
