# 故意出错的样例（flow_demo 可复现用例）

这里放**故意注入错误**的 NL / DSL 样例，用 `demo/flow_demo.py` 跑完整闭环，
检验强流程 Agent 能否**检测 → 修复 → 重跑 → DONE**。每个样例对应一条检测规则。

含自然语言解析或 LLM 修复的闭环需要 `.env` 凭据，以及本机 MFEM（RUN）；
下面的 L2 三组验证只需 MFEM，不调用 LLM。
只想看 L1 **运行前检测**是否触发时，用 `--sanity-only`（不需 LLM/MFEM）。

## L2 · 求解器迭代预算耗尽（正确需求 + 受控故障注入）

此例的[自然语言需求](L2_solver_budget.prompt.txt)是正确的：0.1 m 见方均匀板，
左侧 100℃、右侧 20℃、上下绝热，无热源。需求并未限制求解器只能迭代两次。
解析解为 `T(x,y)=100-800*x`（x 单位为米）；一阶四边形有限元可表达该线性场。

[故障 DSL](L2_solver_budget.json)只把正常配置的 `numerics.solver.max_iter=1000`
改成 `2`，模拟解析后配置污染或错误数值配置。该值合法且不触发本例的运行前检查，
预期实际求解后出现 `not_converged`，由 H 层 `raise_iteration_budget` 修复。
不关闭 sanity，不降低模型质量，不要求 LLM 故意犯错。

完整三组实验（不调用 LLM，需要本地 MFEM）：

```bash
venv/bin/python scripts/verify_solver_budget_repair.py
```

脚本分别运行正常配置、故障且关闭运行后修复、故障且允许一次修复。
必须同时满足：正常配置直接成功；故障组实际运行、不收敛、被诊断后停止；
修复组经一次 H 层修复成功；全部配置除迭代上限外不变；修复后的 25×25 个采样点
相对解析解最大绝对误差不超过 `1e-5 K`。故障场还必须被同一解析解判定器拒绝。
该限值针对可精确表达的线性验证问题，不是复杂仿真的通用阈值。

每次使用新的 `workspace/repair_solver_budget/run_*/`，保存三组输入/最终 DSL、
轨迹、诊断、求解器报告、场误差及 `summary.json`。所有运行产物已由现有规则排除。

2026-09-28 本地实测：正常组 `done`、0 次修复；故障无修复组 `halt`、
最大绝对温差 `92 K`；故障修复组 `done`、1 次 H 层修复，迭代上限 `2→1000`。
正常组和修复组的最大绝对温差均约 `9.095e-13 K`，12 项判据全部通过。
此处极小误差源于线性解析解可被 Q1 精确表达，不代表复杂任务的普遍数值精度。

在交互 demo 中观察同一修复过程：

```bash
venv/bin/python demo/flow_demo.py --yes --dump-solution \
  --repair-policy deterministic_only --no-llm-diagnose \
  demo/faulty/L2_solver_budget.json
```

单独运行正确需求可用 `--prompt demo/faulty/L2_solver_budget.prompt.txt`，但这不保证
产生故障。若研究 LLM 修复对照，可使用同一故障 DSL 配合
`--repair-policy llm_only --no-llm-diagnose`；该路径需要 LLM，三组离线验证不包含这一对照。

**实验定位：受控故障恢复测试，不是 LLM 自然错误率或真实任务成功率实验。**
它验证现有规则阶梯对迭代预算不足的恢复能力，不能单独证明 LLM 修复有效，
也不能证明该阶梯优于简单的重试策略。这里的故障是实验装置注入的，不是用户需求错误。

---

## L1 · R1 材料参数量程（单位错误）

**错在哪**：导热系数填成 `50000 W/(m·K)`，比任何固体高约 100×（典型区间 0.01–500），
是把 `50` 误填成 `50000` 的单位滑移。SANITY_CHECK 的 `material_out_of_range` 应报 `warning`。

**预期修正**：SANITY_REPAIR 让 LLM 据"偏离倍数/典型区间"把 `conductivity` 重标定回量程内
（实测 LLM 修为 `50.0`，即钢的真实量级），复检通过后 RUN 收敛 → DONE。

### DSL JSON 样例

文件：[`L1_material_unit_error.json`](L1_material_unit_error.json)（0.1m 见方钢板，`conductivity=50000`）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_material_unit_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_material_unit_error.json
```

### NL 样例

把同一个单位错写进自然语言（PARSE 会忠实产出 `k=50000`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方钢板，导热系数50000 W/(m·K)，左边100摄氏度，右边0摄氏度，上下两边绝热，求稳态温度分布"
```

### 预期闭环轨迹（完整闭环）

```
1. (NL 时) PARSE → DSL built
2. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # material_out_of_range 被检出
3. SANITY_REPAIR #1 → [('physics.material.conductivity', 50.0)]   # LLM 重标定单位
4. SANITY_CONFIRM → True
5. SANITY_CHECK → ok                                  # 复检通过
6. RUN → phase=done converged=True
7. PHYS_CHECK → ok=True []
8. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`；
`workspace/flow_out/healed.json` 里 `conductivity` 已在量程内。

---

## L1 · R2 时间步精度（Fourier 数）

**错在哪**：瞬态铜板把时间步长设成 `dt=50s`，比合理值大约 100×（本想 `0.5s`）。
网格 Fourier 数 `Fo = α·dt/h² = 362`（α=k/ρc 热扩散率），远超警告阈值 200——
后向欧拉虽**无条件稳定**（不会数值爆炸），但一步扩散跨越约 √Fo≈19 个网格，
瞬态过程被完全抹平（末态稳态解不受影响）。SANITY_CHECK 的 `time_step_underresolved` 应报 `warning`。

**预期修正**：R2 能反解出建议步长 `dt = Fo_target·h²/α ≈ 1.38s`（目标 Fo≈10），
SANITY_REPAIR 直接采纳该值（比 R1 更确定——R1 只标记不代填），复检通过后 RUN 收敛 → DONE。

### DSL JSON 样例

文件：[`L1_time_step_error.json`](L1_time_step_error.json)（0.1m 铜板瞬态，`dt=50`，左 500℃ / 右 20℃）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_time_step_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_time_step_error.json
```

### NL 样例

把同一个时间步错误写进自然语言（PARSE 会忠实产出 `dt=50`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方铜板，导热系数400 W/(m·K)，密度8960 kg/m³，比热容385 J/(kg·K)，左边固定500摄氏度，右边固定20摄氏度，上下两边绝热，初始温度20摄氏度，做瞬态热仿真，总时长100秒，时间步长50秒"
```

### 预期闭环轨迹（DSL 完整闭环）

```
1. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # time_step_underresolved 被检出
2. SANITY_REPAIR #1 → [('numerics.time.dt', 1.3798400000000002)]   # 反解 Fo≈10 的建议步长
3. SANITY_CONFIRM → True
4. SANITY_CHECK → ok                                  # 复检通过
5. RUN → phase=done converged=True
6. PHYS_CHECK → ok=True []
7. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`；
`workspace/flow_out/healed.json` 里 `dt` 已使 Fo≤25（LLM 采纳的具体值随网格而变——
NL 里若选了更细网格，dt 会更小，如 ≈0.84，同样收敛）。

---

## L1 · R3 移动热源步长（每步位移 vs σ）

**错在哪**：光斑半径 σ=0.005m 的高斯热源以 0.02 m/s 扫过钢板，时间步却设成 `dt=1s`——
每步位移 `0.02×1=0.02m ≈ 4σ`，远超警告阈值 3σ。移动热点一步跳过 4 个光斑宽，
沉积的热斑互不重叠，扫描轨迹会断成**一串珠子**（bead/alias），而非连续尾迹。
SANITY_CHECK 的 `moving_source_understepped` 应报 `warning`。

**预期修正**：R3 反解出建议步长 `dt = 0.5σ/speed = 0.5×0.005/0.02 = 0.125s`（每步 ~0.5σ），
SANITY_REPAIR 直接采纳，复检通过后 RUN 收敛 → DONE。修 `dt` 不修 σ（σ 是用户的物理光斑宽）。

### DSL JSON 样例

文件：[`L1_moving_source_step_error.json`](L1_moving_source_step_error.json)（0.1m 钢板，移动高斯源 v=0.02、σ=0.005、`dt=1`，网格 100×100 已够解析 σ，故只触发 R3）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_moving_source_step_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_moving_source_step_error.json
```

### NL 样例

把同一个移动步长错误写进自然语言（PARSE 产出移动高斯源 + `dt=1`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方钢板，导热系数50 W/(m·K)，密度7850 kg/m³，比热490 J/(kg·K)，一个高斯热源（光斑半径0.005米，峰值1e8 W/m³）从坐标(0.01,0.05)以0.02米每秒沿x正方向移动，初始温度20摄氏度，做瞬态热仿真，总时长4秒，时间步长1秒"
```

### 预期闭环轨迹（DSL 完整闭环）

```
1. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # moving_source_understepped 被检出
2. SANITY_REPAIR #1 → [('numerics.time.dt', 0.125)]   # 反解 0.5σ/步 的建议步长
3. SANITY_CONFIRM → True
4. SANITY_CHECK → ok                                  # 复检通过
5. RUN → phase=done converged=True
6. PHYS_CHECK → ok=True []
7. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`。
注：NL 版里 LLM 常默认较粗网格（32×32），会**额外**触发已有的高斯空间分辨率检查
（`gaussian_underresolved`），于是一次修复同时把 `resolution` 和 `dt` 都补上——空间与时间分辨率一起解决。

---

## L1 · R4 内嵌小块分辨率（每块跨几个网格）

**错在哪**：0.1m 方板正中嵌一个 0.01m 见方的铜芯片（多材料 gmsh 后端），网格却只用 10×10——
单元尺寸 0.01m，芯片每边只跨 `0.01/0.01 = 1` 个网格，低于警告阈值 2。这么粗的网格几乎
"吃"不下这个小块：形状被网格量化、内部温度场与材料反差都不可信。
SANITY_CHECK 的 `region_underresolved` 应报 `warning`。

**预期修正**：R4 反解出建议分辨率——让最小内嵌块每轴至少跨 4 个网格：
`res = ceil(0.1×4/0.01) = 40 → [40,40]`。SANITY_REPAIR 直接采纳，复检通过后 RUN（gmsh 重新划网格）收敛 → DONE。修网格不修 box（box 是用户的物理几何）。

### DSL JSON 样例

文件：[`L1_region_resolution_error.json`](L1_region_resolution_error.json)（0.1m 方板，基体 + 0.01m 铜芯片内嵌，`resolution=[10,10]`，gmsh 后端）

```bash
# 只看检测（不需 LLM/MFEM/gmsh）
python demo/flow_demo.py --sanity-only demo/faulty/L1_region_resolution_error.json
# 完整闭环：检测 → 修复 → gmsh 重划 → 重跑 → DONE（需 .env + MFEM + gmsh）
python demo/flow_demo.py --yes demo/faulty/L1_region_resolution_error.json
```

### NL 样例

把同一个"小块 + 粗网格"错误写进自然语言（PARSE 产出内嵌区域 + 粗网格，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1×0.1米方板，基体材料导热系数1 W/(m·K)，正中央嵌一个0.01米见方的铜块（导热系数400，x和y都从0.045到0.055米），网格用较粗的10×10，左边固定100摄氏度，右边固定0摄氏度，上下绝热，求稳态温度分布"
```

### 预期闭环轨迹（DSL 完整闭环）

```
1. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # region_underresolved 被检出
2. SANITY_REPAIR #1 → [('domain.mesh.resolution', [40, 40])]   # 每块≥4网格的建议分辨率
3. SANITY_CONFIRM → True
4. SANITY_CHECK → ok                                  # 复检通过
5. RUN → phase=done converged=True                    # gmsh 重划网格后重跑
6. PHYS_CHECK → ok=True []
7. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`；
`workspace/flow_out/healed.json` 里 `resolution` 已让最小内嵌块每轴 ≥4 网格。
注：R4 需 gmsh 后端（多材料）；若本机无 gmsh，`--sanity-only` 仍可验证检测。

---

## 3D / 路径复杂样例（同一套规则，复杂几何 / 时变）

前面 R1–R4 用最小 2D 样例演示单条规则；下面是 **3D 与移动路径**的复杂样例，同样"检测 → 修复 → 重跑 → DONE"，
并借助自适应存帧产出连贯的 3D 动画 / 温度场。均实测跑到 DONE；NL 也实测能解析成对应 3D DSL 并触发规则。

| 文件 | 触发规则 | 场景 | 自愈 |
| --- | --- | --- | --- |
| [`L1_3d_path_scan.json`](L1_3d_path_scan.json) | R3 | 3D 钢板，高斯激光沿 U 形路径扫描，`dt=1s`（每步 3.5σ，轨迹起珠） | `dt→0.14s`，22 帧连续扫描 |
| [`L1_3d_inclusions.json`](L1_3d_inclusions.json) | R4 | 3D 立方体基体内嵌两个 0.02m 铜芯片，粗网格 `[8,8,8]`（每块 1.6 网格） | gmsh 重划 `[20,20,20]` |
| [`L1_3d_moving_timestep.json`](L1_3d_moving_timestep.json) | R2 | 3D 铜板，又宽又慢的移动热点（σ=0.03、v=0.001），`dt=25s`（Fo=261） | `dt→0.96s`，53 帧 |

R2 这条特意把热点设成**又宽又慢**，让每步位移仅 0.83σ（R3 不触发），孤立出 Fourier 数问题——
说明 R2（扩散时间精度）与 R3（移动步长）虽同作用于 `dt`，判据彼此独立。

```bash
# JSON 完整闭环（3D 需时更久，几十秒~几分钟）
python demo/flow_demo.py --yes demo/faulty/L1_3d_path_scan.json
python demo/flow_demo.py --yes demo/faulty/L1_3d_inclusions.json
python demo/flow_demo.py --yes demo/faulty/L1_3d_moving_timestep.json
```

对应 NL（实测解析为 3D DSL 并触发规则）：

```bash
# R3 · 3D U 形路径激光扫描
python demo/flow_demo.py --yes "三维0.1×0.1×0.03米钢板（导热系数50 W/(m·K)，密度7850，比热490），初始温度20摄氏度，一束高斯激光（光斑σ=0.017米，峰值1e8 W/m³）在上表面z=0.027米处沿U形路径扫描：t=0在(0.02,0.02)、t=1到(0.08,0.02)、t=2到(0.08,0.08)、t=3到(0.02,0.08)，做瞬态热仿真，总时长3秒，时间步长1秒"

# R4 · 3D 内嵌铜芯片
python demo/flow_demo.py --yes "三维0.1米立方体，基体导热系数1 W/(m·K)，内嵌两个0.02米见方的铜芯片（导热系数400），一个占x/y/z从0.02到0.04米、另一个从0.06到0.08米，网格用较粗的8×8×8，左面固定100摄氏度、右面固定0摄氏度，其余绝热，求稳态温度分布"

# R2 · 3D 又宽又慢的移动热点（孤立 Fourier 数问题）
python demo/flow_demo.py --yes "三维0.1×0.1×0.02米铜板（导热系数400 W/(m·K)，密度8960 kg/m³，比热385 J/(kg·K)），初始温度20摄氏度，一个又宽又慢的高斯热点（σ=0.03米，峰值2e6 W/m³）从坐标(0.03,0.05,0.01)以0.001米每秒沿x方向缓慢移动，做瞬态热仿真，总时长50秒，时间步长25秒"
```
