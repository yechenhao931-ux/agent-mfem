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
    Check -->|通过| Done[保存结果]
    Done --> View[交互式 HTML 网页]
    Check -->|失败| Diagnose[规则诊断 / LLM 辅助诊断]
    Diagnose --> Repair[D / H / L / U 分层修复]
    Repair --> Confirm[确认修改]
    Confirm --> Sanity
    Diagnose -->|能力不支持或预算耗尽| Halt[停止并记录原因]
```

图中省略了运行前检查的独立修复分支；实际路由见 [pipeline.py](agent_mfem/flow/pipeline.py)。

| 模块 | 当前实现 |
| --- | --- |
| 自然语言 → DSL | 通过工具调用填写几何、材料、边界、热源和离散参数；Pydantic 校验与归一化；必要时追问用户 |
| 确定性生成 | 从 DSL 生成 MFEM C++；支持内置规则网格与 Gmsh；保留字段到代码的定位信息 |
| 检查与修复 | 运行前参数检查、编译 / 运行诊断、温度等物理检查；D 确定性修正、H 规则阶梯、L LLM 修复、U 用户介入 |
| 实验与观测 | 独立参考程序、采样点温度场对比、重复运行、物理字段差异统计、JSONL 日志与 API `usage` 用量统计 |
| 网页可视化 | 嵌入网格与温度数据，支持三维旋转、缩放、网格边线、时间帧播放、点值探测与 PNG 导出 |
| 对照 Agent | [Self-Loop](agent_mfem_self_loop/README.md) 提供自由工具调用 / 编码路径，供后续与强流程进行对照 |

### 支持范围

- 二维矩形、三维长方体；Gmsh 多区域几何与受约束的长方体空腔 / z 向贯穿孔。
- 稳态导热、后向欧拉瞬态导热；单材料与分区域材料参数。
- Dirichlet 定温、Neumann 热流、对流换热；常量体热源、移动高斯体热源和三维顶面移动狭缝热流。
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

case9 另外保存了独立手写几何、P2 参考程序以及空间、时间和联合加密检查；候选 DSL 使用 P1、`dt=1 s`，默认参考使用 P2、`dt=0.5 s`，在 t=200 s 比较。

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

先构建并检查 case9 的参考场，再运行 NL 重复测试：

```bash
python scripts/verify_case9.py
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
agent_mfem_self_loop/ # 自由编码 Agent 对照实现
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

- 接入任务级 Context 的存储、阶段视图与恢复机制，并评估约束保持、修复过程和用量变化。
- 接入知识检索到具体 Flow 节点，记录检索证据的实际使用。
- 扩充有独立判定依据的复杂用例、真实解析偏差与故障修复实验。
- 在统一模型、预算和任务集上比较强流程、Self-Loop 及上下文策略。
