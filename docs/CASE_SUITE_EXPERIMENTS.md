# 多用例执行、修复消融与汇总

`scripts/run_case_suite.py`复用`repeat_case.py`，串行执行多个case/实验组。
默认只准备计划；只有`--run`才调用模型或求解器。`--dry-run`优先于`--run`。
本次新增执行工具和用例清单，没有新增物理用例，也没有把开发用例标成独立留出集。

## 先准备计划，再执行

在agent-mfem根目录运行：

```bash
# 小批次：case113、116、119，不调用API，也不编译求解
venv/bin/python scripts/run_case_suite.py -k 1

# 只执行case119，真实NL入口，重复5次
venv/bin/python scripts/run_case_suite.py case119 -k 5 --run

# 七个开发用例；各case的阈值、探针密度写在清单中
venv/bin/python scripts/run_case_suite.py \
  --suite benchmark/suites/thermal_core.json -k 5 --run
```

`smoke.json`是三个已有基准的执行清单，`thermal_core.json`是七个开发问题的清单。
它们的阈值是工程配置，尚未做跨用例正负样本标定。缺少prompt或参考mesh/GF时，
整个批次会在调用模型前报错，避免跑到中途才发现不能评分；脚本不自动生成或更换参考答案。
已有参考文件可用`prepare_references.py --case 117/118/119`等对应准备脚本生成。

新增case时，在JSON的cases数组中增加`case/family/split/reference_tolerance/probe`，
固定DSL实验再填写`initial_dsl`。同一基础物理问题的改写、平移和旋转应使用相同family；
同一family跨development/heldout会被拒绝。这个检查不替代人工判断数据是否参与过开发。

## 修复与快照消融

```bash
# 固定同一份初始DSL，跳过NL解析；所有组一致绕过前置SANITY
venv/bin/python scripts/run_case_suite.py \
  --suite benchmark/suites/repair_development.json --entry dsl --no-sanity \
  --arms no_repair rules full -k 5 --run

# 只比较NL解析是否附带已填写DSL快照
venv/bin/python scripts/run_case_suite.py case119 \
  --arms full snapshot_off -k 5 --run
```

`full`使用普通Flow的D/H/L/U混合修复，`rules`设置`deterministic_only`，
`no_repair`把运行失败修复和SANITY修复预算均设为0，但仍保留检查；默认ZZ为report，不进行精度修复。
`--no-sanity`则彻底绕过前置检查，且只能用于固定DSL实验。它是隔离实验，不代表完整用户流程。
NL入口中的解析、Schema归一化和默认补齐仍存在，不能把`no_repair`说成取消了所有处理。
独立的精度决策对照现使用`accuracy_report / accuracy_p_first / accuracy_h_first / accuracy_llm`，
固定同一初始DSL、普通修复与预算，见[精度策略说明](ACCURACY_STRATEGIES.md)。旧`rules`组保持原语义。
为了隔离修复因素，多组修复消融必须使用固定DSL；快照消融只允许NL入口的full/snapshot_off两组。
每组内连续运行k次，起始组别按case轮换，并非逐轮随机交错；不要据此宣称消除了全部顺序效应。

本入口**没有开启proactive result_review或网格审阅**。研究case115的该机制时，继续使用
`venv/bin/python scripts/compare_case115_review.py --help`查看原有两组对照入口；
不能将普通Flow修复消融和该审阅实验合并统计。

## 产物和失败记录

新批次默认位于`workspace/case_suites/<UTC时间_随机ID>/`：

- `experiment.json`：完整命令、用例/物理分组、配置、Git版本、源码与输入哈希、任务状态。
- `inputs/`：原始NL副本；固定DSL入口另保存所有组共享的DSL副本。参考答案不放入模型提示词。
- `jobs/<序号_case_arm>/stdout.log`：运行日志；`result/runNN/`保存DSL、CPP、mesh/GF、PVD及LLM日志。
- `reports/after_job_NNN/`：每个任务结束后的增量汇总；`report/`为最终JSON/CSV/Markdown汇总。

每次重复独立采用`--run-timeout`墙钟预算，默认900秒，覆盖被测流程的解析、LLM、
网格生成、编译及全部重算；外部验收在被测流程结束后另行执行，不计入该预算。
`--solve-timeout`默认120秒，限制单次求解进程；编译和网格生成受整轮总限时控制。
每轮用独立工作进程执行，保存`runNN/execution.json`、`worker_input.json`、`stdout.log`和`stderr.log`。
清理进程组并确认退出后才记录结果和评分。超时轮不评分残留GF，已返回的usage保留为已知部分；
后续重复重新获得完整预算。每30秒报告进度及日志位置。

`--job-timeout`改为可选的case/arm总限时兜底，默认不设置，不再让全部k轮共享1800秒。
显式设置它仍可能使后续轮次来不及开始，未运行轮次保留为NOT_RUN，不当作模型失败或成功。
Ctrl+C或TERM会清理当前独立worker及其编译/求解进程，并保留已完成轮次和中断记录。
该清理适用于继承worker进程组的Agent生成器/网格/求解过程；Codex终端工具的独立session由其比较入口另做scope跟踪。
缺失tokens保留为空，并保留usage完整性标记，不按0计。
返回码0表示各执行任务正常结束，**不表示所有仿真验收通过**；1表示整轮超时、任务或控制器错误，130表示中断。
汇总新增`runs_timeout`与每轮`run_wall_timeout_s`；批任务超时与某一重复超时分别统计。

源码和原始输入仍在原路径使用，每项任务前后核对哈希；变化时停止后续任务。
这不是文件系统访问隔离。模型别名记录在子实验中，不代表锁定了服务商底层权重版本。
不自动恢复旧批次；再次运行创建新目录，`--output-dir`也拒绝覆盖已有目录。

## 验收范围和离线汇总

**共同验收 v1 已接入 case113、116、119**，规则见 [COMMON_ACCEPTANCE.md](COMMON_ACCEPTANCE.md)。
它和 Codex 双组入口调用同一个评测器；汇总新增 `acceptance_status`、`acceptance_numerical`、
`acceptance_quality`，该三例的 `external_status` 也使用共同验收。
原 `reference_status` 保留为旧通用采样结果，不能替代新共同验收，尤其 case119 现用 774 点。

流程完成、参考场误差、外部case检查和ZZ分别报告，不合成一个含糊的成功率。
case100检查DSL契约，case105–107检查声明语义，其余未注册case标记外部检查NOT_RUN。
这些旧检查范围与共同验收不同，不能合并统计为统一成功率。
ZZ只评价空间风险；共同验收的瞬态过程检查评价导出场的总误差，不能分离时间与空间离散误差。

```bash
# 不调用模型、不重求解；使用已有GF执行外部检查并写入新的reports子目录
venv/bin/python scripts/summarize_case_suite.py /绝对路径/批次目录

# 连场采样也不执行，只汇总已保存的指标
venv/bin/python scripts/summarize_case_suite.py /绝对路径/批次目录 --no-external-checks
```

与Codex+ECNU的整体对照仍使用独立目录中已有的`run_comparison.sh caseX -k N`；
它已经支持多用例批跑和JSON/CSV/Markdown汇总。两类实验的配置、版本和验收范围应分别保留。

## 2026-11-02 小规模实际执行测试

使用smoke清单中的case113、116、119，各跑一次固定DSL规则组、固定DSL关闭修复组，
以及经用户授权的真实ECNU NL组，共9次真实MFEM运行。前两组各3次均未调用API。
真实NL组使用ecnu-max别名、temperature=1.0，三次均完成解析和求解，生成GF、mesh及PVD。

| 用例 | 固定DSL规则组：Max/量程 | 固定DSL无修复组：Max/量程 | 真实NL组：Max/量程 | NL参考判定（2%） |
| --- | ---: | ---: | ---: | --- |
| case113 | 3.9413% | 3.9413% | 15.5952% | FAIL |
| case116 | 0.0117% | 0.0117% | 0.9311% | PASS |
| case119 | 0.1247% | 0.1247% | 0.2930% | PASS |

三组均为report模式，空间ZZ均未达到2%。case119另外通过声明语义、密采样和输出检查；
case113/116在通用报告中仍标记外部语义检查NOT_RUN，不把参考误差通过冒充完整需求验收。
JSON/CSV/Markdown的行数与关键指标一致，失败结果保留，没有因子进程正常退出而改为PASS。

成功联网的NL批次共6次API请求，usage完整报告51326 tokens。此前受限网络批次的三个
Connection error单独保留，tokens为未知，不能纳入模型能力/数值成功率统计。
本次各case/组只有一次执行，是脚本连通性与结果保留测试，不是可靠性或修复效果研究。

以上是接入共同验收前的历史口径，不能当作共同验收结果。共同验收会补查中间时刻；
例如真实 NL case116 的最终场通过，但 1 s 的最大误差约 5.03 K，未满足 0.5 K 的过程门槛。

记录：[case_suite_smoke_runs_20261102.json](results/case_suite_smoke_runs_20261102.json)。
真实NL批次：`workspace/case_suites/20261102T063621Z_9c1d22bb/`。
