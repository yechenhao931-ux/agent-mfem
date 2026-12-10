# Agent-MFEM

**面向热传导仿真的自然语言 Agent：从需求描述到有限元求解、诊断修复与交互式结果网页。**

Agent-MFEM 是一个软件工程硕士研究项目。系统用 LLM 将自然语言需求转换为经过校验的热仿真 DSL，再由确定性代码生成器生成 MFEM C++ 程序；编译、求解、物理检查和修复由显式工作流组织。

当前覆盖二维 / 三维稳态与瞬态导热、多材料区域、部分带孔几何、移动热源，以及浏览器内的温度场查看。项目仍在持续开发和补充实验。

[快速开始](#快速开始) · [工作流程](#工作流程) · [网页结果](#网页结果) · [实验结果](#实验结果) · [项目结构](#项目结构)

![三孔薄板瞬态导热：项目实际生成的交互式网页，t=200 s](docs/assets/case9-viewer.png)

*case9：三个上下贯穿孔的三维薄板，显示 t=200 s 的温度场。图片来自真实 MFEM 计算结果及项目 HTML 导出器。*

## 工作流程

```mermaid
flowchart LR
    NL[自然语言需求] --> Parse[LLM 工具调用<br/>构建并校验 DSL]
    Parse --> Sanity[物理与数值参数检查]
    Sanity --> Run[生成 GEO / C++<br/>网格、编译与求解]
    Run --> Check[运行与物理结果检查]
    Check -->|通过| Accuracy[无参考解 ZZ 空间指标]
    Accuracy -->|指标满足 / 明确未覆盖| Done[保存结果与检查范围]
    Accuracy -->|未满足| AccuracyRepair[LLM 受限升阶 / 均匀加密]
    AccuracyRepair --> Confirm
    Accuracy -->|证据无效 / 预算耗尽| Halt
    Done --> View[交互式 HTML 网页]
    Check -->|失败| Diagnose[规则诊断 / LLM 辅助诊断]
    Diagnose --> Repair[D / H / L / U 分层修复]
    Repair --> Confirm[确认修改]
    Confirm --> Sanity
    Diagnose -->|能力不支持或预算耗尽| Halt[停止并记录原因]
```

图中省略了运行前检查的独立修复分支；实际路由见 [pipeline.py](agent_mfem/flow/pipeline.py)。

### 无参考解的空间精度检查（ZZ）

`run_from_intent` / `run_repair_loop` 默认在物理检查后执行 `ACCURACY_CHECK`。
`AccuracyPolicy.mode` 区分 `report`（只记录风险）和 `adaptive`（尝试精度改进）。
流程 API / `flow_demo.py` 保留默认 `adaptive`；`repeat_case.py` 默认 `report`，适合固定离散实验。
两种实验模式必须分开统计；Codex 双组脚本仍沿用其自适应 Agent 配置，不受 repeat 默认值影响。
`report` 模式下，ZZ 超标或无有效指标会保留 `needs_refinement` / `unavailable` 和 warning，
不调用精度修复 LLM、不修改 DSL，求解与原有物理检查通过即可 `done`；`done` 不等于 ZZ 达标。
编译失败、不收敛、原有物理检查失败仍走原有处理；求解前自由度安全上限仍会停止执行。
当前 v2 覆盖 HeatDSL 已支持的 **稳态/瞬态、单材料/多材料、标量导热**
（2D/3D，builtin 或 Gmsh，包括带孔、对流边界、移动体热源/面热源）。
这不是对辐射、相变、非线性或任意热方程的通用误差保证；仍以当前 DSL 的能力为边界。

检查不读取参考 GF 或解析温度公式：MFEM 从当前解恢复梯度，计算导热系数加权的
ZZ 能量型指标，除以当前解的导热能量半范数得到相对指标。默认目标为 `0.02`，
是尚未跨用例标定的工程策略，不是“真实温度 RMS 小于 2%”或严格误差上界。
**指示器通过不证明物理需求、边界条件或几何建模正确，也不覆盖时间误差。**

多材料使用 `SetFluxAveraging(1)`，按材料网格属性分别恢复梯度，不跨材料界面平滑。
这依赖网格与材料界面对齐且属性正确；它不是界面热流连续性或整体能量守恒的独立验收。
当前使用 `SetWithCoeff(false)`：恢复梯度，能量积分再乘导热系数，避免重复加权。

瞬态在**每个已求解时间步**重新计算 ZZ，与可视化保存频率无关；不是仅检查最终场，
也不检查求解前的初始投影。取所有步的最大相对指标作为本轮判断，保存最差时刻、
最差步与最终步的证据；每步详细记录写入 `zz_samples.jsonl`，聚合诊断保持固定大小。
每步重新创建估计器以避免 MFEM 对未变网格的缓存复用。所有步必须有效，否则为 `unavailable`。
`temporal_status=not_assessed` 明确表示**尚未判断时间步长是否足够小**；不自动改时间步。
每步计算增加开销，依然受单次求解超时约束。瞬态加密/升阶后从头重算整个时间区间。

在 `adaptive` 模式未达到目标时，现有 LLM 补丁工具只能从控制器给出的候选动作中选择一个：
全局阶次增加 1，或 `domain.mesh.refine` 增加 1（均匀加密，不是局部 AMR）。
代码同时校验白名单与整个候选 DSL，拒绝改材料、热源、边界、求解器容差、
输出路径、验收目标，以及降阶/粗化/无效修改。用户确认后才应用并重算；`--yes` 自动确认。
自然语言入口对阶次/网格描述进行保守锁定：提到相关设置时冻结对应动作，除非识别到
明确的升阶/加密许可；否定优先。例如 case8 保持一阶、允许加密，case100/101 不自动调整。
这是中英文常见表达的确定性防护，不是完整语义解析，复杂表述应人工核对最终策略。
JSON/DSL 入口没有原始需求，需用 `--accuracy-lock-order` / `--accuracy-lock-mesh` 或
`AccuracyPolicy(allow_order_increase=False, allow_mesh_refinement=False)` 显式锁定。
网格锁定同时约束 SANITY 网格建议和 ZZ 精度补丁；其他 SANITY 检查仍独立运行。
两项均锁定时仍计算指标，adaptive 未达标则 HALT，
保留仿真产物和风险证据，不偷偷改变数值设置，也不标记为精度通过。

自然语言解析请求还会携带当前自由度上限和低开销网格指导：未指定三维网格时，
默认按各轴尺寸分配单元（最长轴 16、每轴至少 2），避免薄板厚度方向机械使用 16 层。
显式填写的网格不被这个默认值覆盖。对内建结构化网格，SANITY 的网格增加建议预留
一次均匀加密余量（通常初始预算为上限的 `1/2^dim`，但不偷偷粗化已有网格），
先合并各轴建议再限制总成本；预算内无法消除的分辨率警告仍保留，后续用实际 ZZ 判断。
LLM-only SANITY 补丁也受相同资源限制。Gmsh 的 `resolution` 只是密度提示，
不能用结构化网格公式精确预算，仍由生成后实际 DOF 检查兜底；该预算也不是 RAM/耗时保证。
`accuracy_report.json` 保存 `mesh_budget_history` 和剩余 `sanity_issues`。
若实际自由度超限，运行结果不再被标为求解成功，重复测试明确报告预算原因，
不再误导为忘记 `--dump-solution`，也不会给可能残留的旧 GF 打分。

稳态结果审阅可额外开启 `--llm-result-review --review-allow-mesh`，让模型调整内置
quad/hex网格各方向单元数。每个准备接受的候选都必须通过相同物理下的双网格采样温差验证，
并受修复、审阅、验证求解及自由度预算约束。使用方法与case115实测见
[网格修复与空间验证](docs/MESH_REVIEW.md)。这不是任意CAD重网格或严格误差上界。

```sh
# 默认开启；case1 可触发升阶或加密。不把解析解反馈给 LLM。
venv/bin/python demo/flow_demo.py --prompt case/case1/prompt.txt --yes --dump-solution

# 自定义空间指标目标和改进预算
venv/bin/python demo/flow_demo.py --prompt case/case1/prompt.txt --yes \
  --accuracy-target 0.01 --max-accuracy-attempts 2 \
  --accuracy-max-order 4 --accuracy-max-dofs 200000

# 恢复旧版“物理检查通过即结束”的行为（消融）
venv/bin/python demo/flow_demo.py --prompt case/case1/prompt.txt --no-accuracy-check

# 固定离散设置：保留 ZZ 判断，禁止自动升阶/加密
venv/bin/python demo/flow_demo.py examples/transient_heat_multi_through_holes_3d.json \
  --accuracy-mode report --accuracy-lock-order --accuracy-lock-mesh --dump-solution
```

重复实验分别显示流程状态、参考误差判定、ZZ 状态/指标/模式，分别统计通过数，不再将它们合成
一个含糊的“成功率”。`--tol` 仅控制参考误差；`--accuracy-target` 仅控制 ZZ 阈值。
关闭/缺失 ZZ 不计达标；评分缺失、零参考量程等不可评估情况显示 N/A/ERROR，不填零。
参考误差判定仍要求有效求解来源：正常完成，或有成功求解证据且仅停在后续 ZZ 阶段。
编译/运行/物理检查失败不能借用目录中残留的旧 GF 获得参考误差 PASS。

```sh
# 默认 report：ZZ 风险不会一票否决固定离散任务
venv/bin/python scripts/repeat_case.py case/case100 -k 5 --tol 0.0834 --temperature 1.0

# 专门研究自动精度改进（仍遵守原始需求限制）
venv/bin/python scripts/repeat_case.py case/case1 -k 5 --accuracy-mode adaptive

# 离线重报已有结果：不调用模型、不求解，不修改原 summary.json 或 HALT
venv/bin/python scripts/repeat_case.py \
  --report-only workspace/repeat_case100/20261008_100400 --tol 0.0834
```

新实验保存 `experiment.json`（两种阈值/模式）、逐轮 `summary.json` 以及 `report.txt/report.json`。
离线重报写入原目录下新的 `reports/<id>/`，记录源文件 SHA256；旧实验无配置时必须显式给 `--tol`。
DSL 物理签名比较忽略未被引用的孔名称与排列，但保留孔坐标等物理字段；不改写原始 DSL。
这只是比较规范化，不应将它带来的“一致”全部归因于 LLM 或 DSL 的理解能力。

默认最多 2 次精度改进，最高候选阶次 4，求解前实际自由度上限 200,000。
自由度预测用于筛选动作；实际上限在创建有限元空间后、组装/求解之前检查，
**不是内存分配的硬隔离**。每次运行沿用求解 timeout；该模块不承诺整个流程的墙钟硬截止。
在 `adaptive` 模式，连续两步指标未明显下降、重复 DSL、缺失/非有限指标、近零能量无法归一化、
LLM 失败或预算耗尽均明确 HALT，不冒充达标。`deterministic_only` 或无 LLM 时，
若指标不满足则交回用户，不暗中调用模型。

`workspace/flow_out/accuracy_report.json` 保存策略、每轮 DSL/指标/热点单元/耗时、
补丁建议与是否接受；终端显示最终指标与停止原因。`satisfied` 仅指所配置的 ZZ 目标满足；
`unsupported` / `disabled` 不等于精度通过。再次运行同一工作目录会覆盖最后产物和报告，
批量实验应使用独立工作目录。Python 可传入 `accuracy_policy=AccuracyPolicy(...)`，
配置类位于 `agent_mfem.accuracy`，独立于 LLM 可编辑的 DSL。
瞬态逐步日志只保留工作目录中最新一次重算，历次聚合证据保存在 `accuracy_report.json`。
已增加真实 MFEM/Gmsh 回归：瞬态逐步更新与加密、多材料界面、三维带孔、移动窄缝；
其中复杂几何测试使用缩小网格/时间区间，并不代表所有原始 case 已完成精度标定。

2026-10-08 另以现有标准 DSL 完整运行 case100（200 步）和 case101（100 步），
两者都能生成逐步 ZZ；最差指标分别约 0.232512（1 s）和 0.509352（0.1 s）。
这是本机确定性 MFEM 验证，不是新一轮 LLM 解析实验，也不是温度相对误差；
固定需求下均超出当前未跨用例标定的 0.02 目标，应报告空间分辨率风险而非通过。

MFEM 接口参考：[ZienkiewiczZhuEstimator](https://docs.mfem.org/4.8/classmfem_1_1ZienkiewiczZhuEstimator.html)。
本实现采用恢复梯度再由 `DiffusionIntegrator` 加权能量的方式，保持
`SetWithCoeff(false)`，避免在该能量计算中重复乘入导热系数。

| 模块 | 当前实现 |
| --- | --- |
| 自然语言 → DSL | 通过工具调用填写几何、材料、边界、热源和离散参数；Pydantic 校验与归一化；必要时追问用户 |
| 确定性生成 | 从 DSL 生成 MFEM C++；支持内置规则网格与 Gmsh；保留字段到代码的定位信息 |
| 检查与修复 | 运行前参数检查、编译 / 运行诊断、温度等物理检查；D 确定性修正、H 规则阶梯、L LLM 修复、U 用户介入 |
| 实验与观测 | 独立参考程序、采样点温度场对比、重复运行、物理字段差异统计、JSONL 日志与 API `usage` 用量统计 |
| 网页可视化 | 嵌入网格与温度数据，支持三维旋转、缩放、网格边线、时间帧播放、点值探测与 PNG 导出 |

### 支持范围

- 二维矩形、三维长方体；Gmsh 多区域几何与受约束的长方体空腔 / z 向贯穿孔。
- 稳态导热、后向欧拉瞬态导热；单材料与分区域材料参数。
- 空间导热系数、时空 Dirichlet 定温、Neumann 热流和对流换热。
- 空间初温、常量及公式体热源、移动高斯体热源和三维顶面移动狭缝热流。
- 不同功能的组合受 DSL 和后端约束，例如带孔几何目前不支持任意多材料 / 高斯源组合。详见 [schema.py](agent_mfem/dsl/schema.py) 和 [用例说明](case/README.md)。

[领域知识库](knowledge_base/README.md) 已有知识卡、检索和检索评测模块；[Context](agent_mfem/context/DESIGN.md) 已有设计与基础数据结构。这两部分尚未完整接入主 Flow，当前展示的结果不代表 RAG 或 Context 已取得性能提升。

## 快速开始

以下命令在 macOS / Linux shell 中执行。需要 Python 3.10+、C++ 编译器、CMake，以及可用的 MFEM 4.8 静态库；复杂几何还需要 Gmsh。

### 1. 安装 Python 环境

```bash
git clone https://github.com/yechenhao931-ux/agent-mfem.git
cd agent-mfem
python3 -m venv venv
source venv/bin/activate
python -m pip install -e . numpy matplotlib gmsh
```

以上命令默认克隆 `main` 主分支。二进制 VTK / 更丰富的可视化依赖可以按需安装：

```bash
python -m pip install -r display/requirements.txt
```

### 2. 准备 MFEM

将 MFEM 4.8 源码放在与本仓库平级的 `../mfem-4.8/`，可使用串行构建：

```bash
cmake -S ../mfem-4.8 -B ../mfem-4.8/build \
  -DMFEM_USE_MPI=OFF -DMFEM_USE_METIS=OFF
cmake --build ../mfem-4.8/build -j 4
export MFEM_DIR="$(cd ../mfem-4.8 && pwd)"
```

运行器使用 `$MFEM_DIR/build/libmfem.a`。已有 MFEM 时，直接把 `MFEM_DIR` 指向对应源码根目录即可；可用 `gmsh -version` 检查几何工具。

### 3. 配置 LLM

首次使用时将 [.env.example](.env.example) 复制为 `.env`，填入自己的令牌；已有 `.env` 时直接编辑：

```dotenv
ECNU_API_KEY=your-api-key-here
ECNU_MODEL=ecnu-max
ECNU_BASE_URL=https://chat.ecnu.edu.cn/open/api/v1
ECNU_VERIFY_SSL=true
```

客户端也支持 `OPENAI_API_KEY`、`OPENAI_MODEL` 和 `OPENAI_BASE_URL`。配置应指向支持 Chat Completions 工具调用的接口，具体服务能力以提供方为准。`.env` 不进入 Git。

### 4. 运行仿真

自然语言输入：

```bash
python demo/flow_demo.py --yes --dump-solution \
  "一块0.2米乘0.1米的二维矩形板，导热系数50 W/(m·K)，无热源，左边100℃、右边20℃、上下绝热，求稳态温度分布。"
```

也可以通过 `--prompt` 读取 UTF-8 编码的需求文本文件（支持多行）：

```bash
python demo/flow_demo.py --yes --dump-solution --prompt case/case101/prompt.txt
```

`--prompt` 不可与位置参数或 `--sanity-only` 同时使用；相对文件路径以当前工作目录为准。

瞬态边界的温度、Neumann热流、对流系数和环境温度支持时间公式，例如`T(t)=100*sin(pi*t/40)`。DSL的`temperature`可写成
`{"type":"expression","expression":"100*sin(pi*t/40)"}`；自然语言解析工具默认已接入，t以秒计。
`flux/h/t_inf`使用相同对象；对流系数变化时每步更新系统矩阵。支持四则运算及sin/cos/exp，保留常数写法。
自然语言需求可直接用LaTeX公式（分式、上下标、隐式乘法和单位），由模型转换为受限DSL表达式；两个`.txt`示例已采用此格式。
示例与独立数值验证见[时变边界](docs/TIME_DEPENDENT_BOUNDARIES.md)。

瞬态初温 `physics.initial_temperature` 和体热源 `physics.source` 都可用 `{"type":"expression","expression":"..."}` 表达。`x`、`y`、`z` 为全局坐标（米），`z` 用于三维，瞬态体热源还可以使用 `t`（秒）。表达式支持四则运算、整数幂（指数从 −16 到 16）、`pi`、`sin`、`cos`、`exp`、`sqrt`、`log` 和 `abs`。初温以 °C 填写，体热源以 W/m³ 填写。求解前用保守区间检查公式的定义域、潜在除零和溢出。公式体热源使用内建单材料网格，空间初温可用于生成的内建或 Gmsh 网格。原有常数和高斯源写法继续有效。

以下示例使用 PDEAgent-Bench v2 的二维 `heat_basic`，由规则生成 MFEM 代码，并输出初始及后续的温度场。为复现基准的单位扩散系数，示例把导热系数、密度和比热容都设为 1，静态检查会提示比热容低于典型固体范围。 [示例 DSL](examples/transient_heat_formula_2d.json) · [基准出处](https://github.com/YusanX/pde-agent-bench/blob/0ba9853f82a78196796fa4eeaf0951eb4c000a00/data/benchmark_v2.jsonl)

```bash
python demo/flow_demo.py --yes --dump-solution --accuracy-mode report \
  --repair-policy deterministic_only --no-llm-diagnose \
  examples/transient_heat_formula_2d.json
```

集成测试以解析解 `exp(-t)*sin(pi*x)*sin(pi*y)` 校验初始帧、中间帧及最终的 MFEM `.gf`。 [集成测试](tests/test_field_expression_runtime.py)

`physics.material.conductivity` 也可填写空间公式，例如 `{"type":"expression","expression":"1+0.3*cos(2*pi*x)*cos(2*pi*y)"}`。导热系数须在域内严格为正，单位为 W/(m·K)，公式使用内建单材料网格。`physics.boundary.<face>.temperature` 支持空间公式，例如 `{"type":"expression","expression":"20+5*y"}`，瞬态定温还可引用 `t`。空间定温使用内建网格或自动生成的 Gmsh 网格，公式按指定面校验。两项扩展均由 CPU MFEM 求解。 [变导热系数示例](examples/heat_variable_kappa.json) · [时空定温示例](examples/heat_longer.json)

瞬态体热源与定温还可以填写 `type: "piecewise"`，由 `branches` 中的 `t_start`、`t_end` 和 `value` 定义各段，`default` 定义其余时刻的值。每段为左闭右开 `[t_start, t_end)`，段值和默认值都可填常数或公式。MFEM 沿用固定步长后向欧拉，在步末取当前段的值。静态检查会提示当前步长完全错过的显式时间段。 [高斯脉冲和分段定温示例](examples/transient_heat_piecewise_2d.json)

`--yes` 自动采纳修复建议；去掉该参数可人工确认。使用现成 DSL，可以先进行不调用 LLM / MFEM 的检查：

```bash
python demo/flow_demo.py --sanity-only examples/steady_heat_2d.json
```

确定性求解示例：

```bash
python demo/flow_demo.py --yes --dump-solution \
  --repair-policy deterministic_only --no-llm-diagnose \
  examples/transient_heat_multi_through_holes_3d.json
```

成功后主要产物位于 `workspace/flow_out/`：`healed.json`、生成的 C++、ParaView 数据与 `result.html`。用浏览器打开 `result.html` 即可查看结果；LLM 往返与用量记录位于 `logs/`。

### 5. 批量评测 PDEAgent-Bench 热题

在 `agent-mfem` 目录运行，采样与评测需要 `verification` 可选依赖。脚本默认从同级的 `../pde-agent-bench` 检出目录读取 v2 数据，使用 `--mode dsl` 运行全部 50 道热题（二维 40 道，三维 10 道）。该模式由公开物理参数构造 DSL，全程无需模型请求。

```bash
python scripts/run_pdeagent_heat.py
python scripts/run_pdeagent_heat.py --dim 2 \
  --cases heat_basic heat_longer heat_variable_kappa \
  --output workspace/pdeagent_heat_smoke
```

- `--mode nl` 使用当前配置的模型 API，将公开题面交给 Agent 解析。`--mode both` 对同一批题运行 DSL 和自然语言两种模式。参考解仅供本地评测使用。API 返回认证错误 `401` 时，后续自然语言项记为 `skipped_api_auth`，固定 DSL 继续运行。
- `--benchmark PATH` 指定基准数据位置，`--dim 2|3` 和 `--cases ID [ID ...]` 可筛选用例。`--accuracy-mode report|adaptive` 控制空间精度诊断是否触发自适应重算，`--jobs N` 控制并发数（默认 1）。批跑按各入口确定的时间步求解，并核对实际终止时刻。
- `--oracle-python PYTHON` 可指定安装了 DOLFINx 的 Python，使用固定版本基准的参考求解器和校准数据。缺少参考解的用例会标明状态。已知三维题中的公开源项与参考解不一致也会在报告中标注。[数据集版本](https://github.com/YusanX/pde-agent-bench/blob/0ba9853f82a78196796fa4eeaf0951eb4c000a00/data/benchmark_v2.jsonl) · [三维数据问题](https://github.com/YusanX/pde-agent-bench/issues/13)

每道题保留生成的 DSL、结果报告和求解时间正确时的终时刻 `solution.npz`。批次结果写入 `summary.json` 和 `summary.csv`，记录相对 $L_2$ 误差、耗时和 token 用量。候选求解耗时来自本地原生 MFEM 运行，串行并提供官方校准数据时可按基准门槛给出 MFEM 适配判定。`--output` 使用新目录，默认生成 `workspace/pdeagent_heat/run_*`。

## 网页结果

以下均为项目 HTML 查看器的真实截图，未用生成式图片替代仿真数据。温度数值采用相应用例的摄氏温度约定。

### 二维双层复合板

![case5 双层复合材料板的稳态温度分布网页](docs/assets/case5-viewer.png)

左、右端定温，上下绝热；不同导热系数造成界面两侧不同的温度梯度。数据来自 case5 的 `20260826_153135/run04`。

### 三维贯穿孔与表面网格

![case9 三维瞬态温度场，开启网格边线](docs/assets/case9-mesh.png)

case9 的三个孔沿厚度方向贯穿，孔内不建立空气材料；截图开启了网格边线。与首图一样，数据来自 `20260909_120125/run01`，显示 t=200 s。

生成自己的网页：

```bash
python display/paraview_to_html.py workspace/flow_out/solution \
  -o workspace/flow_out/result.html --title "My thermal simulation" --workers 1
```

将输入目录 `solution` 替换为 DSL 中的 `output.name`。网页内嵌数据，生成后不需要 Python 服务；GitHub README 展示 PNG，交互 HTML 在本地打开。更多操作见 [display/README.md](display/README.md)。

## 实验结果

三维散热块联合实验将真实自然语言需求解析为一份冻结的 DSL，在三个网格规模上比较 CPU 与 Metal UMA 求解，使用相同物理位置上的温度、独立顶面平均温升和真实残差验收。[运行方法与配对结果](benchmark/joint_heatsink/README.md)

### 历史重复运行快照

以下结果整理自本地已保存的 `summary.json`，不是本次重新调用 LLM 得到的数据。对每个列出的 case，选择截至 2026-09-11 本地最新、至少含 5 次运行的批次，包含该批次全部运行；case6 尚无这样的批次。

![各用例历史重复运行的误差范围和耗时](docs/assets/benchmark-overview.png)

归一化 Max 误差指采样点最大温差除以参考场采样温度范围。下表给出每批次最差一次的误差；耗时为中位数，包含解析、工作流执行与求解等阶段。

| 用例 | 问题 | 批次 | `done` / 总次数 | 最差归一化 Max | 中位耗时 |
| --- | --- | --- | ---: | ---: | ---: |
| case1 | 二维稳态导热 | 20260826_152349 | 5 / 5 | 0.0706% | 7.8 s |
| case2 | 三维多材料内热源 | 20260824_130307 | 5 / 5 | 2.8751% | 12.7 s |
| case3 | 二维瞬态导热 | 20260824_185334 | 5 / 5 | 0.0571% | 7.4 s |
| case4 | 定温与对流边界 | 20260826_152435 | 5 / 5 | 7.86 × 10⁻⁸% | 7.2 s |
| case5 | 双层复合材料板 | 20260826_153135 | 5 / 5 | 2.05 × 10⁻⁶% | 20.0 s |
| case7 | 三维移动狭缝面热流 | 20260903_013105 | 5 / 5 | 4.15 × 10⁻⁷% | 39.3 s |
| case8 | 三维单贯穿孔稳态导热 | 20260907_181454 | 5 / 5 | 1.5674% | 31.8 s |
| case9 | 三维多贯穿孔瞬态导热 | 20260909_120125 | 5 / 5 | 1.5058% | 37.1 s |
| case100 | case9 的单位换算 / 几何表达变体 | 20260909_171302 | 5 / 5 | 1.5060% | 21.1 s |

**这些是阶段性工程记录。** `done` 表示流程完成，不能替代需求语义、几何和数值正确性判定。历史批次跨越不同代码版本，摘要没有完整记录模型、温度、阈值和 API token，因此不能用来作严格的模型、Context 或 Agent 架构对比。case9 与 case100 是同一物理问题的两种表达，不应合并为独立问题的总体成功率。

极小误差也需要结合参考解方法解释：线性 / 分段线性场可能被当前有限元空间准确表达，相同离散化也可能得到近乎一致的数值结果。它们不等价于普遍达到这种精度。case8 仅采用当前贯穿孔版本的批次，未混入旧封闭空腔结果。

每次运行的原始指标子集、批次路径和源文件 SHA-256 见 [historical_runs.json](docs/results/historical_runs.json)。

### case9 独立参考解验证

case9 另外保存了独立手写几何、P2 参考程序以及空间、时间和联合加密检查；候选 DSL 使用 P1、`dt=1 s`，基准网格用 P2、`dt=0.5 s`，v2 参考用联合加密后的 `dt=0.25 s`，在 t=200 s 比较。

![case9 空间、时间和联合加密验证结果](docs/assets/case9-verification.png)

四项归一化 Max 误差约为 **0.549%、0.0209%、0.534% 和 1.682%**。该次记录还显示缺孔、封闭孔冒充贯穿孔、孔位置错误与比较时刻不一致四类负例被拒绝。

图中预算是预设工程回归检查限值，尚不是标定后的 NL 实验判错阈值。完整数值见 [case9_verification.json](docs/results/case9_verification.json)。

### case101：多贯穿孔 + 窄缝扫描瞬态加热

新增 [case101 自然语言用例](case/case101/prompt.txt)，沿用 case100 的三个贯穿孔，
改为顶面窄缝热流扫描 8 秒、计算到 10 秒。基础边界与孔壁绝热，孔口不吸热，
关闭热源后观察内部温度均匀化。它有厚度方向温差，不再是 z 无关的热场。

```bash
python scripts/verify_case101.py
```

该命令运行独立 MFEM 参考程序、解析热流积分/能量检查、空间与时间加密，
并对照候选 DSL；不调用 LLM，不代表自然语言测试成功率。
参数、21 帧时间序列和网页导出命令见 [case101 用例说明](case/README.md#case101三个贯穿孔长方体的移动窄缝面热流瞬态扫描)。

### 复现实验

case1–9 与 case100–119 的本地评分使用 v2 参考场。历史表格保留各自原始参考版本。[v2 构建参数与验证记录](docs/REFERENCE_PRECISION_V2.md)

如果本地缺少 case9 的参考场，可先生成并安装细网格结果，再运行 NL 重复测试。

```bash
python scripts/verify_case9.py
cp out/case9/space_time_refined/ref.{mesh,gf,meta} case/case9/
python scripts/repeat_case.py case/case9 -k 5 \
  --tol 0.0834 --temperature 1.0 --probe 25
```

这里的 `0.0834` 是可配置的示例阈值，未针对 case9 完成标定。重复测试会将各次结果及用量写入独立批次目录；case100 还可单独检查解析是否满足需求契约：

```bash
python scripts/check_case100.py --sample -k 5 --temperature 1.0
python -m unittest discover -s tests -v
```

测试中的 LLM 用量检查使用模拟 HTTP 响应；部分几何 / 求解集成测试需要本地 Gmsh 和 MFEM。新运行的 `total_tokens` 累加接口返回的 `usage.total_tokens`，不额外计算工具输出；`usage_complete=false` 时用量不完整。历史字符估算 token 与这一口径不可直接比较。

## 项目结构

```text
agent_mfem/
├── agent/          # 自然语言解析、诊断与 DSL 修复
├── dsl/            # Schema、参数检查、GEO / C++ 生成
├── flow/           # 工作流节点与条件路由
├── repair/         # D / H / L / U 修复策略
├── llm/            # LLM 客户端、消息与工具调用
├── knowledge/      # 领域知识检索模块
├── context/        # 专用 Context 设计与基础模型
├── runner.py       # 编译、执行与诊断收集
└── observability.py # 请求日志与 API token 统计
case/                # 自然语言用例、手写 GEO 与参考 C++
examples/            # 可直接运行的 DSL JSON
demo/                # 主流程与单模块演示入口
display/             # ParaView 数据读取与 HTML 查看器
scripts/             # 重复实验、参考解验证与结果比较
tests/               # 单元与集成测试
docs/                # README 图片、精简结果与来源说明
```

`workspace/`、`out/`、网格、解文件、可执行文件和批量网页等大体积生成产物不进入 Git。README 使用的精简结果与 PNG 单独保存在 `docs/`；图片生成方法和来源见 [docs/README.md](docs/README.md)。

## 后续工作

多用例批量执行、固定DSL修复消融、快照消融和失败结果汇总，见
[实验执行脚本](docs/CASE_SUITE_EXPERIMENTS.md)。默认只准备计划，不调用模型：

```bash
venv/bin/python scripts/run_case_suite.py case119 -k 1
```

Agent-MFEM 与 Codex 的 [共同验收 v1](docs/COMMON_ACCEPTANCE.md) 已覆盖 case1、113、116、119：
共享物理声明、实际 mesh/GF、固定物理点参考误差及瞬态 VTK 过程检查。
两边允许自行选择网格与阶次，ZZ 单列；未覆盖或缺少证据的检查不计为通过。

[case1 首次共同验收联调](docs/CASE1_COMMON_COMPARISON_20261112.md) 已完成：
Agent通过并由P1升至P2；Codex超时缺元数据，但已有原生场的额外诊断精度很好。
Codex工具登记与审批接口受到执行环境限制，本轮保留为预实验，不作为公平主对照的正式成绩。

- 接入任务级 Context 的存储、阶段视图与恢复机制，并评估约束保持、修复过程和用量变化。
- 接入知识检索到具体 Flow 节点，记录检索证据的实际使用。
- 扩充有独立判定依据的复杂用例、真实解析偏差与故障修复实验。
- 在统一模型、预算和任务集上比较强流程、通用编码 Agent 及上下文策略。
