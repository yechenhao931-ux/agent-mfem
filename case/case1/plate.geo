// case1 参考网格: 0.1 m x 0.1 m 方形平板, 左下角在原点
//
// 这份 .geo 与 agent_mfem/dsl/geo.py 无关, 是手写的独立参考网格 —— 参考解不能
// 与被测 agent 共用任何代码路径, 否则渲染器的 bug 会在两边抵消。
//
// 用三角形单元(不 Recombine): 与 agent 大概率产出的笛卡尔四边形网格拓扑完全不同,
// 进一步拉开独立性。解析解是 x 的二次函数, P2 三角元的空间恰好包含全部二次多项式,
// 所以参考解在数学上精确, 与网格疏密无关。
//
// 边界属性号(由下面的 Physical Curve 标签决定, reference.cpp 必须与此一致):
//     1 = left   (x = 0)     定温 100 C
//     2 = right  (x = 0.1)   定温 20 C
//     3 = bottom (y = 0)     绝热(自然边界, 无需代码)
//     4 = top    (y = 0.1)   绝热
// 注意: 这套编号是本用例自定的, 与 dsl/faces.py 的 MakeCartesian 约定
// (bottom=1 right=2 top=3 left=4) 不同, 两者互不影响。

lc = 0.0025;   // 特征长度 -> 每边约 40 段

Point(1) = {0.0, 0.0, 0, lc};
Point(2) = {0.1, 0.0, 0, lc};
Point(3) = {0.1, 0.1, 0, lc};
Point(4) = {0.0, 0.1, 0, lc};

Line(1) = {1, 2};   // bottom, y = 0
Line(2) = {2, 3};   // right,  x = 0.1
Line(3) = {3, 4};   // top,    y = 0.1
Line(4) = {4, 1};   // left,   x = 0

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Physical Curve("left",   1) = {4};
Physical Curve("right",  2) = {2};
Physical Curve("bottom", 3) = {1};
Physical Curve("top",    4) = {3};

Physical Surface("plate", 1) = {1};
