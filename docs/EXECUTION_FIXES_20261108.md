# 实验执行修正（2026-11-08）

本次修正执行条件和记录，不改变数值验收阈值，也不重写此前的真实模型实验结果。

## 修正内容

| 问题 | 当前行为 |
| --- | --- |
| case116 的“保持物理条件不变”被误读成禁止加密/升阶 | 按允许/禁止指令的作用范围判断，识别长条件许可；显式禁止、固定字段及调用方锁定仍优先 |
| 全部 k 轮共享批任务限时 | `repeat_case.py` 与 case-suite 新增 `--run-timeout`，默认每轮独立900秒；每轮独立进程执行 |
| 同步网格/编译阻塞异步超时 | 父进程控制整轮墙钟，覆盖解析、LLM、网格、编译、求解与全部重算 |
| 父进程退出后仍有求解器运行 | Agent worker清理其继承进程组；Codex控制器结合任务scope、工具登记和进程身份清理独立session |
| 超时后读取残留温度场 | 超时/中断/worker错误不使用残留GF评分；清理验证失败时阻止外部验收 |
| 超时丢弃已返回usage | 从已刷新日志保留API已报告用量，缺失返回和损坏尾行标记为不完整，不估算或补零 |

外部验收在被测流程停止并确认清理后进行，不计入被测运行预算。实际总耗时仍包含清理开销，另记`process_seconds`和`cleanup_seconds`，不会因清理慢把及时结束的工作误标成超时。

## 命令

```bash
cd /Users/ych/Desktop/GraduationProject/agent-mfem

# 每轮总限时900秒；单次求解进程限时120秒
venv/bin/python scripts/repeat_case.py case/case116 \
  -k 3 --accuracy-mode adaptive --run-timeout 900 --timeout 120

# 只准备批跑：每轮独立限时，默认不设置整个case/arm的共享限时
venv/bin/python scripts/run_case_suite.py case113 \
  --entry dsl --arms no_repair -k 3 --run-timeout 900 --dry-run
```

case-suite的`--job-timeout`现在是可选额外兜底。显式设置它可能使后续轮次无法开始；此时未运行轮次保留NOT_RUN。单轮超时会保存该轮记录，并继续下一轮。中断或清理失败会停止后续执行。

Codex双组入口原有`--timeout`仍是每个执行臂的总预算；单独`run_case.py --run`入口也使用相同的受控执行与清理。新增工具工作进程登记属于执行设施，不向Codex提供DSL生成器或参考答案。

## 记录

- 每轮`worker_input.json`保留被测配置，不写凭据；`worker_result.json`由worker原子写入。
- 每轮`execution.json`保存PID/PGID、预算、返回码、超时/中断、工作与清理时间及清理结果。
- `stdout.log`、`stderr.log`、原有LLM JSONL及原生仿真文件保留。
- suite汇总增加`runs_timeout`、逐轮预算及超时列，区别于`jobs_timeout`。
- Codex工作目录中的随机scope与登记用于区分当前任务，清理报告保留实际结果；进程检查失败会关闭验收，不能把“检查失败”当作“无进程”。

## 验证范围

测试使用本地进程、模型替身及MFEM/Gmsh真实求解；本次未启动远程模型实验。测试环境的模型服务地址指向本机无服务端口，防止意外访问远程服务。

最终完整测试：Agent-MFEM 394项通过；Codex工具与控制器73项通过。Codex工具包执行修正版为1.1.1。四轮本地执行检查均已确认无存活任务进程组。

回归覆盖：长条件许可与显式禁止、同步阻塞、逐轮独立预算、leader先退出、忽略TERM的子进程、父控制器收到TERM、Popen构造期间信号、连续中断、未知进程表、清理失败阻止验收、部分usage及超时GF拒绝评分。

另执行case113固定DSL两轮报告模式：两轮均完成、usage为0且完整、清理成功；P1结果未达到外部精度门槛，FAIL正确保留。再执行两轮0.5秒强制总超时：两轮分别取得新预算，记录TIMEOUT且不评分残留GF。它们是执行验证，不是新的模型能力或修复策略对比。

原有三例真实Codex对比仍按原始结果保留；执行修正不证明Codex或Agent的任务成功率已经提高。正式论文数据需在冻结修正后的配置后另行采集。随机scope与启动时间检查不是安全沙箱，也不宣称消除所有PID复用竞态。

完整测试与本地批跑日志索引见[机器可读验证记录](/Users/ych/Desktop/GraduationProject/agent-mfem/docs/results/execution_fixes_validation_20261108.json)。
