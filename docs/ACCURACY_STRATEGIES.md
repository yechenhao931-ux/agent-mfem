# 精度决策策略与同起点对照

`--accuracy-mode report`只记录ZZ；`adaptive`在未达标时进行受约束的数值修改。
新参数`--accuracy-strategy llm|p_first|h_first`独立控制精度动作选择。
普通故障修复仍由`--repair-policy`控制；显式指定精度策略后，两者互不替代。

## 策略定义与兼容

| 精度策略 | 每一轮的动作 |
| --- | --- |
| `p_first` | 优先提高一阶；该动作因权限、最高阶次或DOF预算不可用时，才均匀加密一次 |
| `h_first` | 优先均匀加密一次；该动作不可用时，才提高一阶 |
| `llm` | 将当前DSL、ZZ证据、合法候选和历史交给LLM，选择一个候选动作 |

固定策略在每轮重新执行相同优先级，不交替动作，也不在运行后按参考误差更换策略。
三种策略共用候选生成、完整DSL补丁验证、用户确认、停滞检查、次数和实际DOF上限。
禁止通过修改物理条件、求解器容差或验收阈值取得达标。没有合法动作时诚实停止。
固定策略不调用LLM；NL解析或其他修复是否调用模型由各自配置决定。

省略新参数时，`AccuracyPolicy.strategy=null`表示兼容旧行为：精度决策默认使用LLM，
但原`deterministic_only`调用仍在ZZ超标时以`accuracy_requires_llm_or_user`停止。
显式指定`--accuracy-strategy llm`则可在普通修复为`deterministic_only`时独立进行LLM精度决策。
旧的`rules`组不自动改为固定p/h基线。`report`模式只报告空间 ZZ，时间步复算有独立开关。

## 谁可以改变数值参数

自然语言需求中的网格密度、有限元阶数、时间步、求解器容差和迭代上限分别判断。程序识别常见的中英文赋值和授权表述。直接将 JSON 文件交给 `flow_demo.py` 时，只将文件中实际填写的数值视为用户指定值。

| 用户输入 | 正式解所用的参数 |
| --- | --- |
| 网格 40×20×4，时间步 0.1 s | 两项都锁定，超差时记录原因 |
| 初始网格 40×20×4，固定时间步 0.1 s | 网格可根据证据调整，正式解使用 0.1 s |
| 时间步 0.1 s，允许减小时间步 | 从 0.1 s 起算，可采用经过复算的细步解 |
| 使用 Gmsh，网格密度和阶数由系统选择 | 两个数值均可调整 |

`--initial-parameter mesh` 将输入中的网格密度标记为初值，重复该选项可标记 `order`、`dt`、`solver_tol` 或 `max_iter`。原文明确固定或禁止修改时，锁定优先。`--accuracy-lock-mesh`、`--accuracy-lock-order`、`--accuracy-lock-dt` 可直接锁住相应参数。`repeat_case.py --initial-dsl` 跳过需求解析，同时沿用 case 原文的参数权限。

`--temporal-target-k 0.03` 开启半步复算。锁定步长时，细步解仅用于诊断。未锁定时，规则默认可以采用细步解。`--temporal-strategy llm` 让模型在超差时依据实测温差提出步长补丁，程序只接受此次已经复算的半步长。`--no-temporal-adapt` 只比较时间步。`flow_demo.py --confirm-numerics` 可逐次审阅允许的数值补丁。正式运行的锁定字段和时间复算证据分别写入 `accuracy_report.json` 的 `locked_parameter_paths` 和 `temporal_history`。

## 单用例运行

在项目根目录执行：

```bash
venv/bin/python scripts/repeat_case.py case/case113 -k 1 \
  --initial-dsl examples/steady_heat_nafems_t4_2d.json --no-sanity \
  --repair-policy deterministic_only \
  --accuracy-mode adaptive --accuracy-strategy p_first \
  --accuracy-target 0.02 --max-accuracy-attempts 2 \
  --accuracy-max-order 4 --accuracy-max-dofs 200000
```

`demo/flow_demo.py`也接受相同的精度策略与预算参数。自然语言入口仍受原始需求中的
禁止升阶/加密等约束；指定策略不授予修改用户物理需求的权限。

## 四组隔离实验

```bash
venv/bin/python scripts/run_case_suite.py case113 --entry dsl --no-sanity \
  --arms accuracy_report accuracy_p_first accuracy_h_first accuracy_llm \
  --accuracy-target 0.02 --max-accuracy-attempts 2 \
  --accuracy-max-order 4 --accuracy-max-dofs 200000 \
  -k 1 --run
```

移除`--run`可只准备计划。每个case的四组共享一份初始DSL副本，固定相同的普通故障修复
`deterministic_only`，关闭proactive result_review；仅报告组用report，其余用adaptive。
`accuracy_*`组要求固定DSL入口，不与普通修复/快照消融组混合；组别固定策略，不接受全局
`--accuracy-strategy`覆盖。精度预算参数对四组一致，report组不会消耗动作次数。
普通故障修复仍然可能在精度修改之后触发，所有尝试均计入总成本。

`--no-sanity`统一绕过前置修复，用于隔离精度决策，不代表完整NL用户流程。
未传该参数时，各组一致执行原前置检查。上面的空间策略对照没有开启半步复算，case116/119 使用需求规定的时间步。

每轮独立限时、进程清理和源码/输入哈希检查沿用原suite机制。当前仍按case轮换起始组，
同一组的k次连续运行，不能宣称已逐轮随机交错。正式实验需事先冻结运行顺序与协议。

## 结果解释

- `accuracy_report.json`保存策略、每步DSL/签名、ZZ、DOF、候选、实际补丁、确认及停止原因。
- `numerical_history`保存全部runner尝试，包括后续失败尝试与各次耗时。
- `numerical_run_seconds`是这些runner调用的累计时间，包含网格/编译/求解等开销，不能标成纯线性求解时间。
- `seconds`是端到端时间；独立worker入口还包括worker启动/清理，不包括外部参考验收。
- suite的JSON/CSV增加精度模式、策略、累计runner时间、尝试次数和最终DOF。原始逐步记录保存在各run目录。
- 分别报告外部共同验收、真实场误差和ZZ状态；report流程完成不等于精度达标。

参考解只在流程结束后进行外部评测，不输入动作选择。ZZ是空间风险指标，不能据其下降
断言真实温度误差一定下降。只有在相同外部门槛下比较达标率与累计成本，才能评价决策效果。
case113等开发样本及单轮联调不构成留出验证，也不预设LLM优于固定策略。

## 2026-11-17真实联调

case113四组各运行一次，同一初始DSL（32×32、P1），前置SANITY统一关闭，普通修复均为
`deterministic_only`。精度动作预算2次、ZZ目标2%、最高P4、DOF上限200000；每轮总限时300秒，
单次求解限时120秒，temperature=1.0。参考误差由固定1681个物理点进行流程结束后的独立评测。

| 组别 | 实际动作 | 最终ZZ | 外部Max/参考量程 | 总耗时s | tokens | 共同整体验收 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| report | 无 | 7.8819% | 3.9413% | 1.456 | 0 | FAIL：数值超限 |
| p_first | P1→P2 | 1.0749% | 0.1974% | 2.701 | 0 | PASS |
| h_first | refine 0→1→2 | 2.7861% | 0.2580% | 4.121 | 0 | FAIL：ZZ未满足，预算耗尽HALT |
| llm | P1→P2 | 1.0749% | 0.1974% | 4.768 | 2428 | PASS |

LLM组通过当前配置的ECNU模型服务真实调用一次，记录别名`ecnu-max`，usage完整。
其余三组实际模型调用为0。h_first的独立数值与输出质量检查通过；共同整体验收失败项仅为
`execution.completed`，因为流程按内部ZZ目标停止。不能把该停止描述成温度场数值超限。

四组初始DSL签名相同，执行前后源码/输入哈希不变，无超时，全部进程清理完成。
这一轮中p_first与LLM得到同一结果，固定策略更省时间和tokens；没有观察到LLM优于升阶优先。
完整回归418项通过（103.310秒）。原始批次：
`workspace/case_suites/20261117T025212Z_071b7c9e/`。
可审计摘要及文件哈希：[验证记录](results/accuracy_strategies_case113_20261117.json)。

## 2026-11-23 决策重放与三维瞬态对照

### case111 同一 P3 决策点

从历史真实请求中冻结了前三次求解在**第三次决策前**可见的记录，其中最后一条是当前 P3 的指标和热点。两个实验组都收到原需求、当前 DSL、热点、自由度、2% ZZ 目标和相同的两个候选动作。有历史组额外收到前两条记录，其中包括实测指标、动作和当时的提案理由。原提案理由属于模型陈述。参考温度场只在本地复算结束后参与打分。

使用当前版本的修复提示和工具，每组分别向 ECNU 的 `ecnu-max` 采样五次，温度为 1.0，逐对交替调用顺序。每次用独立请求，只允许一次工具决策，保留无效输出和失败。原轨迹运行时采用了当时的提示和服务端默认温度，原轨迹中的加密决策作为开发案例单列。核对本批次十份实际请求，移除前两条历史后，序列化消息与工具定义的哈希全部相同。

| 输入 | 选 P4 | 选加密 | 无效或出错 | 平均 API tokens |
| --- | ---: | ---: | ---: | ---: |
| 当前记录 | 5 | 0 | 0 | 3,250 |
| 当前记录加前两条历史 | 5 | 0 | 0 | 5,118 |

从同一未加密网格复算当前方案和两个候选，各运行一次。脚本校验 Gmsh 基础网格与归档的 SHA-256。温差使用 case110 同物理问题的冻结 P2 数值参考，在 926 个实体采样点计算。耗时包含构网、编译和执行。

| 方案 | 实际自由度 | ZZ | 外部最大温差 K | 外部 RMS 温差 K | 运行耗时 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| P3 原网格 | 20,530 | 6.431% | 0.01566 | 0.00318 | 3.95 |
| P4 原网格 | 45,385 | 5.015% | 0.02072 | 0.00548 | 6.14 |
| P3 均匀加密一次 | 142,219 | 4.042% | 0.02099 | 0.00595 | 13.38 |

这个决策点上，两组选择相同。两个候选都降低了 ZZ，且均未达到 2% 目标，与冻结参考的温差均略有增加。加密的 ZZ 最低，升阶成本较低。五次重复衡量的是同一决策点上的采样波动。[逐次动作、理由、usage、输入哈希与复算数据](results/case111_decision_replay_20261123.json)

在项目根目录运行。默认只复算三个本地分支，添加采样参数才会调用已配置的 ECNU 服务。默认读取本地 v1 归档，复现上表的评分。用 `--reference-version v2` 可按新版参考场重新评分。重放脚本会核验参考场与几何的哈希。[v2 参考解构建与验证](REFERENCE_PRECISION_V2.md)

```bash
venv/bin/python scripts/replay_case111_decision.py
venv/bin/python scripts/replay_case111_decision.py --samples-per-arm 5
```

### case118 三维瞬态冷却

从相同的 12×8×4 六面体网格、P1、1 s 时间步开始，每组各运行一次。比较保持原设置、升阶一次和均匀加密一次。固定数值输入，关闭前置修复，三组使用零次模型调用。统一验收采用 729 个内部点和 26 个表面、棱与角点，在 1、10、30、60、120 s 对照独立的三维 Robin 解析级数。时序阈值沿用该开发用例已有的 0.5 K。最终 GF 按冻结参考场在同一组点上的温度量程检验，阈值为 2%。

| 方案 | 最终自由度 | 最差逐步 ZZ | 1 s 导出场最大温差 K | 120 s 原生场最大相对温差 | 整体验收 |
| --- | ---: | ---: | ---: | ---: | --- |
| 仅报告 | 585 | 45.90% | 3.158 | 2.153% | FAIL |
| 升至 P2 | 3,825 | 11.04% | 1.385 | 1.757% | FAIL |
| 网格加密一次 | 3,825 | 32.77% | 1.824 | 1.857% | FAIL |

两个动作在相同的最终自由度下降低了早期温差，升阶降得更多。两者的最终 GF 都通过，但第 1 秒仍超差，且用完一次空间调整预算后 ZZ 仍高于目标。此处可比较固定动作的效果；模型在这个场景会如何选择仍待检验。该用例参与过开发。[共同契约](../benchmark/contracts/comparison/case118.json) · [逐时刻误差、运行成本与对照核查](results/case118_spatial_actions_20261123.json)

```bash
venv/bin/python scripts/run_case_suite.py case118 --suite benchmark/suites/thermal_core.json \
  --entry dsl --no-sanity --arms accuracy_report accuracy_p_first accuracy_h_first \
  --accuracy-target 0.02 --max-accuracy-attempts 1 --accuracy-max-order 4 \
  --accuracy-max-dofs 200000 --run-timeout 300 --solve-timeout 120 -k 1 --run
```
