# Agent-MFEM / Codex 共同验收 v1

两边的运行结果使用 `agent_mfem/benchmark_acceptance.py`，只在结果布局适配上不同。
验收读取已生成的文件，不调用模型、不修改 DSL、不重新运行候选求解器、不向模型暴露参考答案。
首次使用可能编译 MFEM 场读取辅助工具；这不是重做候选仿真。

本版覆盖 case1、case113、case116、case119 四个均匀矩形/长方体问题。
其余 case 的旧检查继续保留，但共同验收为 NOT_RUN/INCOMPLETE，不能计入该协议的成功率。
契约位于 `benchmark/contracts/comparison/caseX.json`，不替换 case100 原有的 DSL 重执行契约。

## 同一份契约、同一组物理位置

| 项目 | 两边相同的标准 |
| --- | --- |
| 输入 | 保存的原始 NL 与契约中的 SHA256 匹配 |
| 执行 | 正常交付，未超时；Agent 的 HALT 单独保留为未完成交付 |
| 物理声明 | 原点、尺寸、材料、源项、边界、初温、需求明确指定的时间设置 |
| 实际网格 | MFEM 重新加载，维数、包围盒、总体积与契约符合 |
| 原生温度场 | MFEM 标量 GF、有限系数、固定物理位置处的有限温度 |
| 最终精度 | 相同位置相对独立参考的 Max/参考量程，四例均不超过 2%；case1 使用解析函数，其余使用冻结的参考 GF |
| 输出 | CPP、mesh/GF、PVD 及实际引用的 PVTU/VTU 完整，所有帧温度数组有限 |
| 瞬态过程 | 指定关键时刻的实际 VTU 场与独立解析函数比较 |
| 输出一致性 | 最后一帧 VTU 与最终 GF 在同一组物理点处比较 |

网格拓扑、密度、有限元阶次和求解器不作为统一限制，原始需求有明确规定时除外。
不要求 Codex 生成 DSL；它在 `output/metadata.json` 提供普通 `model_spec` 物理声明。
Agent 从保存的实际 DSL 投影出同样的声明字段。声明均使用 SI 单位和摄氏度；
实际 GF/VTU 允许 degC 或 K，验收统一转换到摄氏度，温差用 K 报告。不支持坐标单位 mm 的结果。

物理声明匹配并不能证明 C++ 完全实现了声明。实际网格、温度场和时序是另一组独立证据，
仍不是对任意 C++ 程序的形式证明，也不是几何或整个连续温度场的严格误差界。

## 首批冻结门槛

| 用例 | 最终 GF 采样 | 必须保存的时刻（秒） | 过程场抽查 | 过程 Max 上限 |
| --- | --- | --- | --- | --- |
| case1 | 41×41 个背景网格中心，直接比较解析温度 | 稳态最终场 | 无瞬态过程 | — |
| case113 | 41×41 个背景网格中心 | 稳态最终场 | 无瞬态过程 | — |
| case116 | 41×41 个背景网格中心 | 0、1、4、10、20、40、60 | 1、4、10、20、40、60 s | 0.5 K |
| case119 | 三条轴向线及边界/观测点，共 774 点 | 0 到 32 s，每 1 s | 1、8、20、32 s | 2 K |

最终场保留 RMS、Max、参考量程和相对 Max；RMS 是诊断值，不另设通过门槛。
case116 的 0.5 K 来自已有 `verify_case116.py` 的过程回归预算；case119 的 2 K 是
以激励幅值 100 K 的 2% 设置的初版过程门槛。它们与最终场按参考量程归一化的 2% 分别判断。
最后一帧与 GF 的差异使用相同过程预算；case1、case113 使用 GF 量程的 2%。
这些都是未跨案例标定的工程门槛，不是 NAFEMS 或 COMSOL 官方允差。
必须在正式实验前冻结，不根据某一组是否通过来调整。

case1 的独立解析参考为 `scripts/case1_reference.py`，计算
`T(x,y)=100+3200*x-40000*x*x`（摄氏度，坐标为米）。它满足
`-50*T_xx=4e6`、左右定温 100/20 ℃和上下绝热；峰值为 x=0.04 m 处的 164 ℃。
验收无需生成或读取 case1 的参考 GF，也不调用 Agent 的 DSL 渲染器。
解析实现和独立手写参考程序的哈希均冻结在契约内；归一化量程来自同一组采样位置，
不把采样 Max 当作连续区域的严格最大误差。

过程场使用实际 VTK 单元连接构造临时 MFEM P1 场，再在固定物理位置插值，
不会用点云重新剖分网格。支持 ASCII 线性三角形、四边形、四面体、六面体、棱柱和棱锥。
高阶有限元可导出细分线性 VTK 单元；原生 GF 仍保留实际高阶有限元。
不支持的 VTK 表示标记 NOT_RUN，不能算 PASS。此处验证的是导出的时空结果精度，
不能单独将总误差分解为空间误差和时间离散误差。

## 状态含义

- PASS：该契约的全部必需检查通过。
- FAIL：存在已确认的不满足项，包括执行失败、声明错误、缺失产物或误差超标。
- ERROR：参考文件完整性或验收环境等错误，不能当作模型失败或通过。
- INCOMPLETE：缺少必要证据或评测器尚不支持，且没有已确认的失败项。

`overall` 包含交付状态；`quality_status` 排除执行状态，保留文件质量检查结果。
例如 Agent 因内部 ZZ 停止，但最终文件符合外部契约时，可出现 overall=FAIL、quality_status=PASS。
ZZ、修复次数、调用数、耗时和 tokens 由实验报告另列，不是外部精度门槛。
超时/基础设施错误按预先确定的实验政策统计，不能删除失败轮次或把未知 tokens 当零。

## 离线验收已有结果

```bash
# Agent repeat_case 的单轮目录；--prompt 应指向当时保存的原始 NL
venv/bin/python scripts/accept_run.py \
  --case case119 --layout repeat --run-dir /绝对路径/result/run01 \
  --prompt /绝对路径/保存的prompt.txt

# Codex 单次运行目录，下面包含 work/output/metadata.json
venv/bin/python scripts/accept_run.py \
  --case case119 --layout codex --run-dir /绝对路径/codex运行目录

# 双组脚本中的 Agent 单次目录，下面包含 agent_result.json 和 work/
venv/bin/python scripts/accept_run.py \
  --case case119 --layout agent --run-dir /绝对路径/agent_snapshot_on
```

比较目录可自动读取 `work/prompt.txt`；新 case-suite 目录可自动读取批次的 `inputs/caseX/prompt.txt`。
未保存原始 NL 的旧结果可检查数值，但输入身份检查为 NOT_RUN，整体不能算完全通过。
报告写入新的 `workspace/common_acceptance/` 子目录；不覆盖旧实验。
退出码：0 PASS，1 FAIL，2 ERROR，3 INCOMPLETE。

两个批量入口已接入共同验收：

```bash
# 只准备计划，不调用模型
venv/bin/python scripts/run_case_suite.py --suite benchmark/suites/smoke.json -k 1
../codex-deepseek/run_comparison.sh case113 case116 case119 -k 1 --dry-run
```

实际执行需在第一条命令后加 `--run`，或移除第二条的 `--dry-run`，会消耗模型额度。
两入口目前的模型采样参数和 Agent 精度策略仍不同；共同验收接通不代表预算、模型配置和顺序效应也已统一。

每份报告保存契约、评测源码、参考文件和候选产物的 SHA256；候选文件在验收结束时再次核对。
参考文件或原始 NL 变化会在新批次开始前拒绝使用旧契约，避免静默更换答案。
这些完整性检查不是文件系统访问隔离，当前运行工作区仍需另行建立隔离。

## 2026-11-02 离线回放

对已有三个批次的九份 Agent 结果重新验收，未新增模型调用，也未运行新的 Codex 实验。
真实 NL 批次的结果如下：

| 用例 | 最终 GF 的 Max/参考量程 | 共同验收 | 主要不满足项 |
| --- | ---: | --- | --- |
| case113 | 15.5952% | FAIL | 最终场超过 2% |
| case116 | 0.9311% | FAIL | 1 s 过程场 Max 约 5.03 K，超过 0.5 K；4/10 s 也超限 |
| case119 | 0.6334%（774 点） | PASS | — |

固定 DSL 的规则组与无修复组均为 case113 FAIL、case116 PASS、case119 PASS。
这是已有结果的重验，不能解释为新的双组对比或修复效果证明。
同一次真实固定 DSL 求解另经 repeat、Agent 和 Codex 三种目录适配，指标与检查状态完全一致；
把正确最终帧冒充 1 s 帧的负对照被过程 oracle 拒绝，最终 GF 检查仍通过。
详细记录见 [common_acceptance_replay_20261102.json](results/common_acceptance_replay_20261102.json)。
## v1.1：二维坐标的等价表示

2026-11-13修正共享声明比较：当`dimension=2`时，origin/size的`[x,y,0]`与`[x,y]`
视为等价。仅接受数值精确为0的第三项，不投影非零z、布尔值或三维模型，也不隐藏x/y错误。
原始声明保留，报告的`normalizations`记录规范化过程；数值参考、采样及阈值不变。
协议标记为`mfem-common-acceptance-v1.1`。既有原始报告不回写，复核应输出到新目录并注明事后复核。
