# case113：NAFEMS T4 二维稳态导热与对流

## 来源与范围

- [NAFEMS 标准基准 P18](https://www.nafems.org/publications/resource_center/p18/)
- [Abaqus 官方 T4 说明、参考结果及输入文件](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm)
- [公开粗网格输入](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nt4xx23c.inp)
- [点 E 坐标与几何说明](https://docs.coreform.com/cifa/latest/verification-manual/problems/heat_transfer/steady_state/nafems-p18-t4/nafems-p18-t4.html)

这里根据公开物理定义重新编写 MFEM 参考程序，没有复制商业软件的模型文件或源代码。
不修改物理问题；数值网格不同于上述软件的原始网格，不声称逐项重现其离散结果。
此例测试模型生成与空间精度，不保证求解器失败或必然触发多轮修复。

## 物理定义

二维矩形域 `[0,0.6] × [0,1.0] m`，导热系数 `52 W/(m·K)`，无体热源。
下边界 `y=0` 固定 `100°C`，左边界 `x=0` 绝热；上、右边界以
`h=750 W/(m²·K)` 向 `0°C` 环境散热。没有瞬态初温、密度、比热输入要求。
自然语言不限定初始网格或阶数，并明确允许加密和升阶。

## 文件与隔离

- `case/case113/prompt.txt`：仅物理需求与数值修改权限，给 Agent 使用。
- `case/case113/reference.cpp`：独立手写 MFEM 求解器，不调用 Agent 模板。
- `examples/steady_heat_nafems_t4_2d.json`：离线模板验证的合法 DSL，不是解析阶段输入答案。
- `scripts/verify_case113.py`：离线构建与验收，不调用远程模型。

参考值、参考场、固定 DSL 都不送给在线 Agent。参考 C++ 使用坐标识别边界，
独立组装扩散和 Robin 边界项，并验证收敛及真实代数残差。
`ref.mesh/ref.gf` 为数值参考而非解析解；程序还输出 ASCII ParaView PVD/VTU。
已随用例提供通过验证的 `ref.mesh/ref.gf` 配对参考文件（96×160、P2）。
`.gitignore` 仅为 case113 的这两个文件增加例外，其他生成物仍排除。
GF 中的有限元系数依赖配套网格，不能单独复制 GF 或用另一张网格读取它。

## 运行

参考场已随用例提供，可以直接运行后面的 Agent 测试。需要重新生成并验证时：

```bash
cd /Users/ych/Desktop/GraduationProject/agent-mfem
venv/bin/python scripts/verify_case113.py
```

该脚本比较 `48×80 P2` 与 `96×160 P2`，再执行 `32×32 P1` 与同网格 `P2` 的 Agent 渲染器。
基线 P1 的未达标结果单独保留，不要求它通过整场精度门槛；参考收敛、P2 整场验收等
验证检查通过后才把较细参考场复制到 `case/case113/ref.mesh` 和 `ref.gf`；
再次执行会更新这两个可再生成文件。日志、源代码、参考可视化和 JSON 报告保留在
每次新建的 `out/case113_*/`，旧报告不会覆盖。

然后执行真实 NL→Agent 测试（需要配置模型，产生 API 消耗）：

```bash
venv/bin/python scripts/repeat_case.py case/case113 \
  -k 5 --tol 0.03 --temperature 1.0 --accuracy-mode adaptive
```

或仅运行一次自然语言任务：

```bash
venv/bin/python demo/flow_demo.py --prompt case/case113/prompt.txt \
  --dump-solution --accuracy-mode adaptive --yes
```

## 三种指标不能混用

1. **公开目标点**：`E=(0.6,0.2) m`，温度约 `18.3°C`。离线脚本要求
   `abs(T_E-18.3)/18.3 <= 3%`。3% 是项目选择，非 NAFEMS 统一标准；
   18.3 是舍入参考值，不能用于声称极高精度。
2. **独立参考场误差**：对齐物理坐标采样，和细 P2 参考比较。验证脚本使用
   41×41 采样点，候选 Max/参考量程不超过 3%；参考加密变化不超过 0.5%，
   点 E 的加密变化不超过 0.1%×18.3 K。均为工程回归门槛，不是严格误差界。
3. **在线 ZZ**：空间误差指示而非点 E 温度误差。脚本只要求证据有效，不要求
   默认候选 ZZ 达标，也不把外部验收通过写成 ZZ 达标。

`repeat_case.py --tol 0.03` 的判据是采样温度场 Max/参考量程 3%，
不会自动执行上述点 E 的 3% 检查。若要核验已生成 GF，可用
`agent_mfem.probe.probe_field(mesh, gf, [[0.6,0.2]])`，然后调用
`scripts.verify_case113.point_check(value)`。单点通过并不证明整场或语义正确。

## 验证边界

离线脚本验证固定 DSL 的渲染、参考场与数值结果，不等价于 LLM 解析正确或自主修复成功。
P2 是脚本指定的对照配置，不是模型决策；不会为让基线通过而放宽 3% 整场门槛。
真实 NL 实验还应检查生成 DSL 的尺寸、材料和四条边界，再报告实际修复次数及终止原因。
若首次即达标，应如实报告零修复，不通过故意降低迭代预算制造失败。

## 本地离线验证（2026-10-26）

报告：`out/case113_ln778f47/verification.json`，没有调用远程 LLM。
细参考点 E 为 `18.25375695°C`，与公开舍入目标的相对差约 `0.253%`。
两套参考的点 E 温差约 `0.00000617 K`；采样整场最大差为量程的 `0.02274%`。

| 固定离线配置 | 求解收敛 | 点 E 温度 | 采样整场 Max/量程 | ZZ 相对指标 |
|---|---|---|---|---|
| 32×32 P1 | 是 | 18.263746°C | 3.9413%，未满足 3% | 7.8819%，未满足 2% |
| 同网格 P2 | 是 | 18.254790°C | 0.19735%，满足 3% | 1.07492%，满足 2% |

这表明“求解收敛和单点验收通过”不等于整场满足设定精度；升阶对照改善了结果。
没有人为压低迭代预算，没有更改物理参数，也没有把离线升阶声称为 LLM 自主修复。
本次筛选仅覆盖上述配置，不保证任意 NL 解析结果必定走同样路径。
