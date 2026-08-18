# 仿真结果置信度算法 + 置信度驱动的闭环修复

> 论文创新点三、四的实施方案。创新点一、二已实现（见 §1），本文档只规划三、四。
> 定稿日期：2026-08-18

---

## 0. 背景与决策依据

### 0.1 约束

- ECNU 软件工程硕士学位论文，**3 个月内送审**
- 单人开发，**只有作者本人可标注**
- 项目 `agent-mfem` 已实现完整的 NL→DSL→渲染→编译→运行→诊断→修复闭环

### 0.2 三条决策依据

**（一）毕业标准校准。** 调研三篇 ECNU 2026 届同校硕士学位论文：

| | masterpaper1 曾梓藩 | masterpaper2 孙瑜 | masterpaper3 黄渊卓 |
|---|---|---|---|
| 题目 | 基于多智能体的社交媒体文本内容审核系统设计与实现 | 基于多智能体协作的血液制品营销情报智能分析系统研究 | 面向智能客服的任务型对话系统架构 |
| 篇幅 | 93 页 | 155 页 | 104 页 |
| 具名创新点 | 2（无名） | 3（Trust Scoring / ForumEngine / Dual GraphRAG） | 2（RAG_NLU / 对话控制层） |
| 实验 | 典型场景+离线样本 | 消融 112 runs + 模型异质性 64 runs + 专家评估，报 Cohen's d=8.13、Fleiss' κ=0.61 | 工业数据集 + 消融，A/B/C 配置对比 |

**结论**：三篇的"创新点"全部是**机制设计**（加权公式、流程编排、栈结构、配置解耦），
无一有算法理论贡献。**现有工作按此标准已够格**，缺的是命名组织与实验数据。

**（二）通用 Agent 算法方向已被占位**，不宜作主创新点：
树搜索回溯（SWE-Search / AprMcts / PSearch）、失败记忆（FailureMem / EvoRepair）、
弃权（AgentAbstain）、成本感知调用（Cost-Aware Stopping）、分层 oracle（TerraProbe）。

**（三）方向取舍**：排除偏数值方法的方向（GCI/Richardson、AMR），
选择偏计算机且实现简单的方向。

### 0.3 为什么选"置信度算法"

1. 把现有 L0/L1/L2 检查器**全部变成证据源**，零浪费
2. 把**二值判据升级为连续值判据**
3. 让修复循环第一次有了**可优化的目标函数**
4. 统一了两个备选方向——置信度即正确性判断，
   "只接受提升置信度的补丁"即非退化约束

---

## 1. 论文骨架（四点，对标 masterpaper3 的分层写法）

**核心矛盾**（对标 paper3 的"LLM 生成发散性 ↔ 工业 SOP 确定性"）：

> 大语言模型的生成发散性 ↔ 数值仿真对确定性、可复现性与物理正确性的刚性要求

| | 内容 | 状态 |
|---|---|---|
| **创新点一**<br>语义理解层 | 面向仿真意图的受约束增量解析框架：受约束增量槽位填充 / 多轮缺失量消解与主动追问 / 假设台账 | ✅ 已实现<br>`agent/intent_parser.py` |
| **创新点二**<br>执行控制层 | 分层修复策略与状态化纠错闭环：D/H/L/U 策略分层解耦 / 阶梯状态持久化 / 多判据冲突仲裁 / 错误反向定位 | ✅ 已实现<br>`repair/` |
| **创新点三**<br>*本文档* | **仿真结果置信度算法**：多源证据隶属度映射 + 加权几何平均 + 最弱维度识别 | ⬜ 待写 |
| **创新点四**<br>*本文档* | **置信度驱动的闭环修复**：以置信度为终止判据与补丁接受准则 | ⬜ 待写 |

创新点一、二**零新代码**，只需按此重新组织进论文。

---

## 2. 创新点三：仿真结果置信度算法

### 2.1 动机

当前终止判据 `phys_check.ok` 是**二值**的，只看三件事：收敛、有限、最大值原理。

**问题**：`demo/faulty/L1_time_step_error.json` 的 `Fo = 362`（瞬态被完全抹平），
却仍然 `converged=true`、温度有界 → **判 DONE**。

同理 `cells/σ = 1.2`（高斯热源被网格吃掉）也能通过。**跑通 ≠ 算对。**

而系统其实已经算出了大量定量证据（`sanity.py` 的 R1–R4、DIAG-JSON 的收敛信息），
只是被当成"警告"丢掉，没有进入最终判断。

### 2.2 算法

**输入**：`RunReport.diag`（DIAG-JSON）+ `SanityReport` + `HeatDSL`
**输出**：`ConfidenceReport(score ∈ [0,1], dims: {name → score}, weakest: str, gated: bool)`

#### 第一步：硬门（gate）—— 不满足则 `score = 0`

- `converged == false`
- `nonfinite_nodes > 0`
- 违反最大值原理（无源纯导热超出边界温度包络）

#### 第二步：软判据 → [0,1] 隶属度

每条都由现有检查器已经算出的量映射而来（见 `SanityIssue.value`）：

| 维度 | 指标（现有字段） | 映射 |
|---|---|---|
| 时间分辨率 | `fourier_number` (R2) | Fo ≤ 10 → 1.0；Fo ≥ 200 → 0.0；中间按 log 插值 |
| 空间分辨率(源) | `cells_per_sigma` | ≥5 → 1.0；≤1 → 0.0；线性 |
| 空间分辨率(区) | `cells_across` (R4) | ≥4 → 1.0；≤1 → 0.0；线性 |
| 网格质量 | `aspect_ratio` | ≤5 → 1.0；≥10 → 0.0 |
| 移动源分辨率 | `ratio_sigma` (R3) | ≤0.5 → 1.0；≥3 → 0.0 |
| 求解器裕度 | `final_residual`/`tol`、`iterations`/`max_iter` | 残差越低于 tol、迭代越远离上限，分越高 |
| 参数合理性 | 材料量程 (R1) | 在典型区间 → 1.0；超出按倍数衰减 |
| 意图完整度 | `len(assumptions)`、用户明确指定字段占比 | 系统臆测越少分越高 |

> 不适用的维度（如稳态问题没有 Fo）**跳过**，不计入。

#### 第三步：聚合 —— 加权几何平均

```
score = (∏ sᵢ^wᵢ)^(1/Σwᵢ)
```

用几何平均而非算术平均：**任一维度趋零则总分趋零**（短板效应），
符合"一个维度彻底不可信则整个结果不可信"的直觉；算术平均会被其他高分维度掩盖。
**这一选择要在论文里论证，并做消融（算术 vs 几何）。**

#### 第四步：最弱维度识别

`weakest = argmin sᵢ`，作为下一轮修复的靶子。

### 2.3 权重标定

权重 `wᵢ` 三种取法，做消融对比：

1. **均匀**（baseline）
2. **专家指定**（按领域经验）
3. **数据标定**：用有解析解的算例算出**真实相对误差**，
   选取使 `score` 与 `1 − 真实误差` 相关性最高的权重

> 第 3 种是本创新点最有说服力的部分：
> **置信度不是拍脑袋定的，是用有真值的算例标定出来的。**

解析解算例（5 个够用，出处 Carslaw & Jaeger《Conduction of Heat in Solids》）：
1D 稳态线性分布 / 两层复合平板稳态 / 半无限体 erfc 瞬态 /
平板一维瞬态 Fourier 级数解 / 带对流边界的稳态。

---

## 3. 创新点四：置信度驱动的闭环修复

改动很小，但改变了闭环的性质——修复第一次有了**可优化的目标函数**。

| 位置 | 现状 | 改为 |
|---|---|---|
| 终止判据 | `phys_check.ok`（二值） | `score ≥ τ`（默认 0.7，做敏感性分析） |
| 补丁接受准则 | 过白名单 + schema 重校验即接受 | **额外要求 `score_new > score_old`**，否则拒绝并走下一级阶梯 |
| 修复靶子 | 由 `Diagnosis.klass` 决定 | 优先修 `weakest` 维度（贪心） |
| HALT 条件 | 预算耗尽 | 增加"置信度连续两轮不提升" |

**"只接受提升置信度的补丁"自动解决判据交易问题**：

`repair/ladder.py` 的 `_coarsen_mesh`（`timeout` 阶梯第 2 级）把 `resolution` 逐轴砍半，
会使 `cells_per_sigma` / `cells_across` 维度分数下降 → 总分下降 → **补丁被拒**，改走其他阶梯。
这是该机制有效性的**直接、可复现的证据**（系统自带反例）。

---

## 4. 代码改动

### 4.1 新建

| 文件 | 内容 | 规模 |
|---|---|---|
| `agent_mfem/confidence.py` | 隶属度函数、加权几何平均、`ConfidenceReport`、最弱维度识别 | ~200 行 |
| `tests/test_confidence.py` | 各维度映射、门控、聚合、最弱维度、边界值 | ~150 行 |
| `benchmark/analytic/` | 5 个解析解算例 + 参考值（权重标定用） | 数据 |
| `benchmark/{faults.json,inject.py,runner.py,metrics.py}` | 故障注入 + 批跑 + trace 缓存 + 指标统计 | ~400 行 |

### 4.2 修改

| 文件 | 改动 |
|---|---|
| `agent_mfem/flow/pipeline.py` | `_phys_check` 后算 confidence；`_done` 条件改为 `score ≥ τ`；`_repair` 接受前比较 score；新增 `confidence_gate` 开关供消融 |
| `agent_mfem/runner.py` | ✅ P0 已做：MFEM 路径探测下沉到 `mfem_dir()`，新增 `is_built()`。此前 `flow_demo` / `bench_material_range` / `runner` 各有一份探测逻辑，`bench_material_range` 那份还有 `for ...: pass` 死循环导致 `$MFEM_DIR` 被无视。现在各入口共用一处，**脚本与单测不再需要 `export MFEM_DIR`** |
| `demo/flow_demo.py` | ✅ P0 已做：新增 `--repair-policy` 与 `--no-llm-diagnose`；后续接 `confidence_gate`。`--sanity-only` 只报告不修复（不改，写作时注明它不能用来验证 D 档自愈） |

### 4.3 复用（不重写）

- `dsl/sanity.py` — R1–R4 的 metric 即置信度证据源
  （`SanityIssue.value` 里已有 `fourier_number` / `cells_per_sigma` / `aspect_ratio` / `ratio_sigma` / `cells_across`）
- `diagnose.py` — `phys_check` 作硬门；`Diagnosis.suspect_fields` 仍是修复白名单
- `repair/` — D/H/L/U 四档，仅在接受准则处加一道判断
- `agent/dsl_fixer.py` — `apply_patch` 白名单 + `from_dict` 重校验护栏不变
- `flow/{flow,node}.py` — 图引擎不改
- `agent_mfem_self_loop/` — 基线对照；`observability.py` — token/trace 统计

---

## 5. 实验设计（四层，对标 masterpaper2）

| 层 | 内容 | 需 MFEM |
|---|---|---|
| **E0 置信度效度** | 5 个解析解算例上验证 `score` 与真实相对误差的相关性 | 是 |
| **E1 消融** | `repair_policy` 三档 × `confidence_gate` 开关；权重三档；算术 vs 几何 | 部分 |
| **E2 模型异质性** | 2–3 个模型跑同一批任务，报 mean±std | 是 |
| **E3 基线对比** | 无修复 / `llm_only` / `self_loop` 自由 Agent | 是 |

### 核心指标

- **假完成率**：现有 `phys_check.ok` 判 DONE 但 `score < τ` 的比例 ← **最有冲击力的数字**
- **判据交易率**：被"score 未提升"准则拒绝的补丁占比
- 置信度–修复轮数曲线；修复成功率、轮数、LLM 调用次数、token

统计口径：每配置 ≥3 seeds 报 mean±std，关键对比给 p 值与效应量。

> **相对三篇标杆的结构性优势**：三篇都得靠人工专家打分（paper2 因此要报 Fleiss' κ），
> 本项目有编译器 + 求解器 + 物理定律作**客观裁判，不需要人工标注**——
> 正好绕开"只有作者本人可标注"的约束。**论文中必须明确指出这一点。**

---

## 6. 执行顺序

| 阶段 | 工作 | 产出 | 依赖 |
|---|---|---|---|
| ~~**P0**~~ ✅ | MFEM 路径探测下沉 `runner.mfem_dir()`；`flow_demo.py` 暴露 `--repair-policy` / `--no-llm-diagnose`；分支合回 main | 消融旋钮可用（已验证，见下） | — |
| **P1**（1 周）| `confidence.py` + 单测（纯 Python，**无需 MFEM/LLM**），先用均匀权重 | 置信度可算 | — |
| **P2**（1 周）| 5 个解析解算例 → 权重标定 → **E0** | 置信度有效性证据 | P1 |
| **P3**（1 周）| 接入 pipeline（终止判据 + 接受准则）；验证 `_coarsen_mesh` 被拒 | 创新点四可跑 | P1, P0 |
| **P4**（2 周）| `benchmark/` 三件套 + 故障注入 → **E1** | 消融数据 | P3 |
| **P5**（2 周）| **E2 + E3** | 全部数据齐 | P4 |
| **P6**（3–4 周）| 写作 | 送审稿 | P5 |

代码约 5 周，实验与写作约 7 周——符合"代码 30% / 实验写作 70%"的配比。

---

## 7. 验证方式

### 回归（每阶段全绿）

```bash
cd /Users/ych/Desktop/GraduationProject/agent-mfem
venv/bin/python -m unittest tests.test_confidence tests.test_repair_policy tests.test_sanity tests.test_knowledge
```

现状：52 passed（加 `test_confidence` 后应更多）。

### 已验证、需固化为 benchmark 回归用例

- **D 档零 LLM 自愈**：`demo/faulty/` 6 个故障均**单轮**修复；
  `L1_material_unit_error` 正确落 L/U 档（R1 故意不给建议值）
- **H 档金标准零 LLM**：`max_iter=2` → 阶梯第 1 级 → `max_iter=1000` → 15 步收敛 → DONE，T∈[0,100]

P0 之后这条已可**直接由 CLI 复现**（无需 `export MFEM_DIR`，无需驱动脚本）：

```bash
venv/bin/python demo/flow_demo.py --yes --quiet --repair-policy deterministic_only --no-llm-diagnose
```

同一故障的三档对照结果（2026-08-18 实测，同为 DONE、同为 `max_iter=1000`）：

| `--repair-policy` | 修复档位 | LLM turns | total_tokens | 耗时 |
|---|---|---|---|---|
| `deterministic_only` + `--no-llm-diagnose` | `H:raise_iteration_budget` | **0** | **0** | 3.1 s |
| `llm_only` | `L` | 2 | 2180 | 11.3 s |

> **这张表本身就是创新点二的实验数据**：确定性阶梯给出了与 LLM **完全相同**的修复
> （`max_iter=1000`），但零 token、快 3.6 倍，且完全可复现。批量化后即 E1 的主结果。

### 创新点三验收

`demo/faulty/L1_time_step_error.json`（Fo=362）当前判 DONE；
加入置信度后其时间分辨率维度应接近 0，总分低于 τ，**不再判 DONE**。

### 创新点四验收

构造 timeout 故障，确认 `_coarsen_mesh` 这一级因降低 `cells_per_sigma`
使总分下降而**被拒绝**，改走其他阶梯。

---

## 8. 参考文献

### 同校标杆（毕业标准）

masterpaper1 曾梓藩 / masterpaper2 孙瑜 / masterpaper3 黄渊卓，ECNU 2026 届

### 同赛道系统（相关工作章）

- ALL-FEM https://arxiv.org/abs/2603.21011 · https://fenics-llm.github.io/
- FEABench https://arxiv.org/abs/2504.06260
- FEM-Bench https://arxiv.org/html/2512.20732v2
- PDE-Agents https://arxiv.org/html/2606.07850
- CAX-Agent https://arxiv.org/pdf/2605.15218
- **PDE-Grounded Intent Verification**（"Your Simulation Runs but Solves the Wrong Physics"）
  https://arxiv.org/pdf/2605.09360 — 最近的"跑通≠算对"工作，本文的置信度是其**连续值推广**
- MCP-SIM（自纠错多 Agent 物理仿真）https://www.nature.com/articles/s44387-025-00057-z

### 方法学

- Patch overfitting 综述 https://dl.acm.org/doi/10.1145/3663529.3663776
- TerraProbe（分层 oracle 检测欺骗性修复）https://arxiv.org/pdf/2606.26590
- LLM 生成测试预言 https://arxiv.org/html/2607.10277v1 · Nexus https://arxiv.org/pdf/2510.26423
- 结构化输出（增量填充优于一次性 JSON）https://arxiv.org/html/2501.10868v1
- 澄清策略（参数重要性建模的空白）https://arxiv.org/abs/2511.08798

### Agent 修复算法（相关工作章要处理）

- SWE-Search / AprMcts https://arxiv.org/html/2507.01827v2
- FailureMem https://arxiv.org/pdf/2603.17826 · EvoRepair https://arxiv.org/html/2605.30105
- AgentAbstain https://arxiv.org/html/2607.10059 · Cost-Aware Stopping https://arxiv.org/html/2607.27083
