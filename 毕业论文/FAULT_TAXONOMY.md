# MFEM 热仿真错误 Taxonomy 与故障注入目录

> 本文档是 P0 实验的地基：把 `agent-mfem` 纠错闭环 Agent 能**检测**与能**修复**的错误，
> 系统性地提取、分层、并落为可复现的**故障注入（fault injection）目录**，用于构造带
> ground truth 的端到端评测集。机器可读版本见 [`benchmark/faults.json`](../benchmark/faults.json)。
>
> 每一条错误都锚定到实现代码（`file:line`），避免 taxonomy 与系统实际能力脱节。

---

## 0. 方法与定位

### 0.1 为什么用故障注入构造 benchmark

纠错闭环 Agent 的评测集必须满足两点：**每个任务有已知正解**（否则无法自动判成功），
且**覆盖真实会踩的错误类别**。手工标注自然语言任务成本高、正解模糊；
相反，从一批**已验证可跑通的正确 DSL**（本项目 12 个 example）出发，对**已知会触发系统
检测器的字段**施加受控扰动，得到的每个变异体（mutant）都满足：

- 触发信号已知（哪个检测器、哪个 `klass`）；
- 正解已知（原始 DSL，或已知的修复方向）；
- 成功判据自动化（修复后重新通过检测器 / 恢复到有界收敛解）。

这是构造带 ground truth 评测集**性价比最高**的路径，也是本项目已经零散验证过的模式
（`FLOW.md` §3.5.6 的 `max_iter=2 → not_converged → 修复 → 收敛` 闭环）。P0 把它系统化。

### 0.2 三层错误模型

系统里"错误"由**三层检测器**产生，分别对应强流程的三个节点。三层的注入成本、是否需要
MFEM、以及考核的 Agent 能力都不同，混为一谈是这类评测最常见的设计缺陷。

| 层 | 检测器（实现） | 流程节点 | 需要 MFEM? | 考核的 Agent 能力 |
| --- | --- | --- | --- | --- |
| **L0 结构校验** | `dsl/schema.py`（pydantic，29 处 ValueError） | `VALIDATE` | ❌ 否 | 非法 DSL 是否被**拒绝**；NL→DSL 解析自纠 |
| **L1 数值合理性** | `dsl/sanity.py`（`sanity_check`） | `SANITY_CHECK` | ❌ 否 | 合法但不可靠的设置是否被**预警并建议修复** |
| **L2 运行/物理错误** | `runner.py` + `diagnose.py` | `RUN`/`PHYS_CHECK`/`DIAGNOSE` | ✅ 是 | 运行期失败是否被**正确分类并逐字段修复** |

> **实验可行性推论**：L0 与 L1 是纯 Python 检测，**不依赖 MFEM 即可构造并运行 benchmark**；
> 只有 L2 需要真编译 + 真运行。因此即便本机未装 MFEM，L0/L1 评测可立即推进，L2 待
> MFEM 环境就绪后补齐。这也天然给出实验的推进顺序。

### 0.3 基例清单（13 个已验证正确样本）

| example | problem | dim | 材料 | 热源 | 后端 |
| --- | --- | --- | --- | --- | --- |
| `steady_heat_2d` | steady | 2D | 单 | 无 | builtin |
| `steady_heat_3d` | steady | 3D | 单 | 无 | builtin |
| `steady_heat_convection_2d` | steady | 2D | 单 | 无 | builtin |
| `gaussian_source_steady_2d` | steady | 2D | 单 | gaussian(静) | builtin |
| `steady_heat_multimat_2d` | steady | 2D | 多(region) | 常数 | gmsh |
| `steady_heat_multimat_3d` | steady | 3D | 多(region) | 常数 | gmsh |
| `steady_heat_inclusions_3d` | steady | 3D | 多(基体+内嵌) | 常数 | gmsh |
| `transient_heat_2d` | transient | 2D | 单 | 无 | builtin |
| `transient_heat_inclusions_3d` | transient | 3D | 多(基体+内嵌) | 常数 | gmsh |
| `gaussian_source_moving_2d` | transient | 2D | 单 | gaussian(匀速) | builtin |
| `gaussian_source_moving_flat3d` | transient | 3D | 单 | gaussian(匀速) | builtin |
| `gaussian_source_path_2d` | transient | 2D | 单 | gaussian(路径) | builtin |
| `moving_slit_surface_3d` | transient | 3D | 单/多 | 顶面 slit(匀速+时间窗) | builtin/gmsh |

---

## 1. L2 运行期 / 物理错误（纠错闭环的核心）

信号源：`runner.probe_dsl` 产出 `RunReport(phase∈{compile,run,done}, ...)`；
`diagnose.phys_check` 判物理合理性；`diagnose.diagnose` 分类为 A/B/C + `suspect_fields`。
`diagnose.py` 实际输出的 6 个 `klass`：

| klass | phase | category | 触发条件（实现锚点） | suspect_fields（白名单） | 可注入性 | ground truth 正解 |
| --- | --- | --- | --- | --- | --- | --- |
| `not_converged` | physical | **A** | `diag.converged==false`（`diagnose.py:67`） | solver 四字段（`diagnose.py:116`） | **高**（首选） | 恢复/增大 `max_iter`；开 `jacobi`；换 `gmres/bicgstab`；放宽 `tol` |
| `nan` | physical | **A** | `nonfinite_nodes>0` 或 `\|T\|>1e7`（`diagnose.py:65,82`） | 材料/热源 + 边界 + solver（`diagnose.py:117`） | **中** | 缩小热源幅值 / 修边界 |
| `timeout` | run | **A** | `report.timed_out`（`diagnose.py:167`） | solver 四字段 + `mesh.resolution` | **中（机器相关）** | 减 solver 迭代规模 / 降分辨率 |
| `out_of_bounds` | physical | **A** | 无源纯导热超出边界温度包络（`diagnose.py:80`） | 边界 + 材料/热源 | **低** | 见 §1.2 |
| `crash` | run | **A** | 非零退出且无 DIAG（`diagnose.py:170`） | 边界 + solver | **低** | 见 §1.2 |
| `compile_error` | compile | **C** | 合法 DSL 渲染后仍编译失败（`diagnose.py:160-164`） | `field_map` 反查字段 | 见 §1.3 | **不改 DSL**（判框架 bug） |

### 1.1 可清晰注入的故障族（benchmark 主力）

**solver 族（→ `not_converged` / `timeout`，category A）—— 首选，信号最干净、正解最明确。**

1. **迭代预算不足**：`numerics.solver.max_iter` → 2 或 3。
   正解：抬回 `>=1000`。适用于全部 12 例。**这是已被验证过的金标准案例。**
2. **病态 + 无预条件**：高导热反差多材料问题上 `preconditioner=none`。
   正解：开 `jacobi` 或换 `gmres`。适用于 `*_multimat_*` / `*_inclusions_*`。
   （对应 `mistake_test.md` #2：上下层 `k=1000/0.01`，不用预条件器 → 病态不收敛。）
3. **容差过紧 + 预算有限**：`tol=1e-14` 且 `max_iter` 不放大。
   正解：放宽 `tol` 或抬 `max_iter`。适用于全部。
4. **超时**：极大 `mesh.resolution` + 弱 solver。正解：降分辨率 / 强 solver。
   ⚠️ 超时耗时依赖机器算力，**非确定性**，评测中须固定超时阈值并单独统计，不与收敛类混算。

**热源幅值族（→ `nan`/blowup，category A）。**

5. **热源开爆**：`physics.source.value`（或 gaussian `amplitude`）→ `1e12`，
   使 `T_max>1e7` 触发 blowup。正解：缩小热源幅值。适用于带源例子。
   （对应 `me.md` 的真实坑"热源开大导致数值爆炸"。注意：现代码 backward_euler 无条件稳定，
   L2 层的 blowup 主要来自**物理幅值过大**而非时间步失稳，见 §2 能力边界。）

### 1.2 检测能力项，但不宜作为"修复任务"注入

`out_of_bounds` 与 `crash` 更适合作为**检测精度**指标，而非修复 benchmark，理由要在论文里讲清楚：

- **`out_of_bounds`**：正确的线性导热解**必然满足最大值原理**（`diagnose.py:77` 的注释即此依据），
  因此在无源问题上人为制造"越界"要么改的是边界本身（那正解就是"改回边界"，循环论证），
  要么根本触发不了。**更诚实的用法**：把它作为**假阳性率**指标——对 12 个正确解跑
  `phys_check`，验证越界检测**不误报**（应 100% 通过）。
- **`crash`（非零退出无 DIAG）**：经 DSL 变异很难在不先被 L0 schema 拦截的前提下触发
  （几何越界/重叠在 `tiling.py` 就被拒）。运行期 crash 多来自能力缺口或框架路径。
  可保留少量 gmsh 相关 crash 样本，但不作为主力。

### 1.3 A/B/C 分类考核（`compile_error` 的正确用法）

`compile_error` 判 **C 类（框架 bug），Agent 不应改 DSL 去迁就 codegen**——这是本系统
**最有论文价值的设计判断**（`diagnose.py:160-164`、`FLOW.md` §3.5.3）。因此它不进修复
benchmark，而是进**分类器正确性**评测：注入一个已知的 render 层 bug（或临时坏模板），
验证系统**判 C 并 HALT**，而非把合法 DSL 改畸形。这条单独度量"该修才修、不该修不乱修"。

> 论文表述建议：把 L2 拆成两个可分别报数的能力——
> ①**修复能力**（solver/热源族的首次修复成功率、修复轮数）；
> ②**分类能力**（A/B/C 判对率，尤其 C 类不误改、B 类不硬修）。二者不要混成一个"成功率"。

---

## 2. L2 能力边界：当前 DSL **无法**注入的错误（必须诚实标注）

盲审与 CCF 审稿最看重"知道自己不能做什么"。以下错误在**当前实现**中不可达，taxonomy 明确排除：

| 声称过但不可达的错误 | 原因（实现锚点） | 影响 |
| --- | --- | --- |
| **CFL / 显式失稳** | `schema.py:269` 时间格式**只实现 `backward_euler`**（无条件稳定）；`FLOW.md` §2 里的 `explicit_euler/rk4` 未落地 | 时间步过大不会失稳，只会不准；`me.md` 的"隐式显式选错"坑当前**注入不出来** |
| **各向异性导热张量失配** | `conductivity` 是标量（`sanity.py:90` 注释确认） | 无法制造张量方向错配 |
| **奇异矩阵（纯 Neumann 稳态）** | `schema.py:361-368` 在 **L0 就拒绝**，到不了运行期 | 属 L0 而非 L2 |
| **热弹性变形 / overlay** | 当前只求温度场，没有位移、应力和热膨胀系数 | 掩模温升已支持，掩模热变形仍不在 benchmark 内 |

> 结论：L2 可注入的**修复类**故障，实质由 **solver 配置恢复**族主导，辅以少量**热源幅值**族。
> 这与代码里唯一被验证过的自愈案例一致，是**可信而非夸大**的评测范围。把这点写清楚，
> 比硬凑"覆盖所有物理错误"更能通过审稿。

---

## 3. L1 数值合理性错误（`sanity.py`，纯离线可跑）

信号源：`sanity.sanity_check` → `SanityReport`，含 4 种 `SanityIssue`。**全部可在无 MFEM 下
离线计算、离线判正解**（检测器是纯 Python），是**当前就能立即运行**的一块 benchmark。

| code | level | 触发条件（实现锚点） | 注入方式 | ground truth 正解 |
| --- | --- | --- | --- | --- |
| `gaussian_underresolved` | warning | `sigma/max(cell) < 3`（`sanity.py:203`） | 粗化 gaussian 例的 `mesh.resolution` 使 cells/σ<3 | 抬 `resolution` 至约 5 cells/σ |
| `gaussian_resolution_margin` | suggestion | `3 <= cells/σ < 5`（`sanity.py:228`） | 粗化到 3–5 区间 | 进一步加密 |
| `slit_surface_underresolved` | warning | 狭缝宽度/边缘尺度不足 3 cells | 粗化顶面切向网格 | 加密到约 5 cells/特征尺度 |
| `moving_slit_understepped` | warning/sugg | 单步位移相对狭缝宽度过大 | 增大速度或 dt | 取 `v·dt <= width/3` |
| `mesh_anisotropy_high` | warning/sugg | `aspect > 5` sugg、`>=10` warn（`sanity.py:99,104`） | 单轴分辨率拉高使 aspect>=10 | 加密粗方向至 aspect<=5 |
| `anisotropic_mesh_solver_risk` | warning | `aspect>=8` 且 solver 弱（`sanity.py:130`） | 高 aspect + `precond=none`/`max_iter<1000` | 开 jacobi + `max_iter>=1000` |

注入锚点字段：`domain.mesh.resolution`（前三条）、`numerics.solver`（第四条）。
适用基例：gaussian 相关 4 例（前两条）；任意可拉伸网格例（后两条）。

---

## 4. L0 结构校验错误（`schema.py`，纯离线可跑）

信号源：`HeatDSL.from_dict` 抛 `ValidationError`（29 处硬校验）。考核的是 **VALIDATE 是否
拒绝非法 DSL**，以及从 NL 出发时 **PARSE 的自纠能力**。同样**无需 MFEM**。
主要可注入条目（非穷举，完整见 `faults.json`）：

| 类别 | 注入方式 | 期望：被拒于 VALIDATE |
| --- | --- | --- |
| 正值约束 | `conductivity`/`density`/`specific_heat`/`tol`/`dt` 置 ≤0 | ✅ |
| 维度一致性 | `size`/`origin`/`resolution` 长度 ≠ `dim` | ✅ |
| 维度↔单元 | 2D 配 `hex`、3D 配 `quad` | ✅ |
| 稳态适定性 | 删到只剩 Neumann 面（`schema.py:361-368`） | ✅ |
| 瞬态必填 | 瞬态删 `density`/`specific_heat`/`initial_temperature`/`time` | ✅ |
| 高斯源约束 | 移动高斯 + `steady_heat`；path <2 点；path 时间非递增；center/path 并存 | ✅ |
| region 拓扑 | region box 越界 / 重叠 / 留空 / 多背景（`tiling.py`） | ✅ |
| 后端约束 | builtin 配 `physics.regions`；gmsh 缺 region 与网格文件 | ✅ |

> 注意：L0 故障**不经过修复闭环**（闭环从已校验 DSL 起步）。它们度量的是
> "非法输入是否被挡住"与"NL→DSL 解析鲁棒性"，须与 L2 修复成功率分开报。

---

## 5. 故障注入目录与评测指标

### 5.1 目录结构

机器可读目录 [`benchmark/faults.json`](../benchmark/faults.json)：每条 fault 定义
`{id, layer, family, expected_klass/issue, expected_category, inject{path,op,value},
applies_to, ground_truth_repair, needs_mfem, notes}`。
`faults × applies_to` 展开即得 benchmark 实例集（预计 100+ 条）。

### 5.2 论文要报的指标（按层）

| 层 | 指标 |
| --- | --- |
| L0 | 非法 DSL 拒绝率（应≈100%）；NL→DSL 首次解析正确率 |
| L1 | 预警命中率、建议采纳后是否消除 issue、假阳性率 |
| L2 修复 | **首次修复成功率**、平均修复轮数、无效 patch 占比、端到端成功率、耗时/token |
| L2 分类 | A/B/C 判对率；C 类不误改率；B 类不硬修率 |
| 对照 | 强流程 Agent vs `agent_mfem_self_loop` 自由 Agent vs 无修复 baseline |
| 消融 | 白名单开/关；规则诊断 vs +LLM 诊断；RAG 不接/BM25/dense/hybrid |

> LLM 有随机性：每组配置至少跑 3–5 次报 mean±std，并至少 2–3 个模型，
> 否则结论会被审稿人质疑为单模型偶然。

---

## 6. 立即可推进 vs 阻塞项

| 工作 | 是否阻塞 | 说明 |
| --- | --- | --- |
| 本 taxonomy + `faults.json` | ✅ 已可做 | 纯分析，已完成 |
| L0/L1 benchmark 构造 + 运行 | ✅ 已可做 | 检测器纯 Python，无需 MFEM |
| L2 benchmark 运行 | ⛔ 阻塞 | 需安装 MFEM 4.8（本机 `~/Desktop/mfem-4.8` 不存在）；`c++`/`gmsh` 已就绪 |
| 对照/消融的 LLM 跑批 | ⚠️ 需配置 | 需 `source .env` 载入 ECNU key（`scripts/setup_ecnu_env.sh`） |
