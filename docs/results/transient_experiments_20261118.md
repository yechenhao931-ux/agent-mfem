# case116、case119 瞬态热仿真实验

2026-11-18。两个开发用例，各策略各一次。系统级对照使用 case116 原始自然语言，做两轮独立配对。

## 从固定 DSL 验证精度策略

同一用例四组的初始 DSL 签名一致。前置 SANITY 统一关闭，普通故障采用确定性规则。case116 固定时间步 0.02 s，case119 为 0.1 s。ZZ 目标 2%，最多两次调整、P4、200,000 自由度，每组限时 300 s。时序误差由运行结束后的共同验收计算。

| 用例 | 策略 | 动作 | 最终 DOF | 最终报告的最差逐步 ZZ | 1 s 温差 Max (K) | 最终场相对 Max | 数值 / 整体 | 耗时 (s) | API tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| case116 | 仅检查 | 无 | 405 | 26.982% | 0.138 | 0.012% | PASS / PASS | 4.07 | 0 |
| case116 | 升阶优先 | 升阶至 P2 | 1449 | 1.866% | 0.185 | 0.038% | PASS / PASS | 8.38 | 0 |
| case116 | 加密优先 | 均匀加密 → 均匀加密 | 5457 | 10.594% | 0.191 | 0.036% | PASS / FAIL | 37.38 | 0 |
| case116 | LLM | 均匀加密 → 升阶至 P2 | 5457 | 0.842% | 0.204 | 0.038% | PASS / PASS | 41.04 | 6,595 |
| case119 | 仅检查 | 无 | 2025 | 6.854% | 0.145 | 0.134% | PASS / PASS | 3.17 | 0 |
| case119 | 升阶优先 | 升阶至 P3 | 5929 | 1.520% | 0.113 | 0.129% | PASS / PASS | 14.21 | 0 |
| case119 | 加密优先 | 均匀加密 | 13041 | 1.628% | 0.104 | 0.130% | PASS / PASS | 21.56 | 0 |
| case119 | LLM | 升阶至 P3 | 5929 | 1.520% | 0.113 | 0.129% | PASS / PASS | 20.37 | 2,833 |

case116 加密两次后 ZZ 仍为 10.59%，触发调整预算上限。其温度场在共同契约的采样时刻均通过。case119 的 LLM 与升阶优先组均从 P2 升到 P3。两个用例的仅检查组也通过了外部温度与交付验收。

## 从原始自然语言对比完整系统

两组使用相同原始需求和 ecnu-max 服务别名。Agent-MFEM 启用解析快照和自适应 ZZ，Codex 配置 MFEM MCP 工具。每组限时 1800 s，第一轮 Agent 先运行，第二轮 Codex 先运行。完整交付同时要求执行完成与统一验收通过。外部参考留在评测端。实验沿用本机的文件访问权限，未实施操作系统级只读隔离。

| 轮 | 系统 | 执行 | 共同验收 | 1 s 温差 Max (K) | 最终场相对 Max | 耗时 (s) | API tokens | 未通过的验收项 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | agent_snapshot_on | COMPLETED | FAIL | 5.228 | 0.946% | 12.39 | 29,121 | field.time_1s, field.time_4s, field.time_10s |
| 1 | codex | TIMEOUT | FAIL | — | — | 1800.26 | ≥28,991,268 | submission.adapter |
| 2 | codex | TIMEOUT | FAIL | — | — | 1800.22 | ≥21,675,201 | submission.adapter |
| 2 | agent_snapshot_on | COMPLETED | FAIL | 1.019 | 0.190% | 8.15 | 17,415 | field.time_1s |

case116 过程温差门槛为 0.5 K，case119 为 2 K。两个用例的最终场最大相对误差门槛均为参考采样量程的 2%。ZZ 在所有求解步计算，时间序列的外部误差在契约指定时刻采样。token 总量含缓存输入。

[四策略逐项验收](/Users/ych/Desktop/GraduationProject/agent-mfem/workspace/case_suites/20261118T050452Z_6fa5c9b0/report/summary.json) · [配对报告](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261118T050810Z_b3608c4b/SUMMARY.md) · [配对汇总](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261118T050810Z_b3608c4b/aggregate_summary.json)

首轮 Codex 运行时 macOS 电源日志记录多次空闲休眠，HTTP 记账时间戳之间最长约 31 分钟。表中为实验脚本的单调时钟耗时。该轮保留，单独标记计时干扰。后续为本批次临时保持系统唤醒。

## 第二轮 Codex 留存温度场的事后核查

任务进程退出并确认清理后，从最终目录读取 solution.mesh、solution.gf 和 61 帧 PVD，沿用共同契约的 1681 个物理点。依照任务单位解释为米和摄氏度，以 solution.meta 声明的 60 s 对齐最终场。1 s 最大温差为 69.046 K，最终原生场最大温差为 79.112 K。原始交付记录保留 TIMEOUT 和数值未完成评测。

[事后采样与文件哈希](case116_codex_round2_field_diagnostic_20261118.json)
