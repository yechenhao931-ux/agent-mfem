# Codex + ECNU + MFEM 工具实测（2026-11-02）

本轮真实运行 case113、116、119，各一次，只重跑 Codex 工具组。CLI 每例限时 900 秒；三例均超时，统一验收 0/3。
启用 MCP 服务及其提示，提供工具包 1.1.0、封装版本 5。但模型实际经终端 CLI 使用工具，观察到的 MCP RPC 调用为 0，不能把本轮解释成 MCP 接口已经被模型采用。

| 用例 | 配置 | 执行 | 共同验收 | 秒 | 最终 Max/K | 最终 Max/量程 | tokens |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| case113 | 历史 Agent 快照+ZZ | COMPLETED | PASS | 16.59 | 0.192198 | 0.1974% | 19278 |
| case113 | 历史 Codex 无工具包 | TIMEOUT | FAIL | 900.04 | 0.0106808 | 0.0110% | 未知（超时） |
| case113 | 本轮 Codex+工具 | TIMEOUT | FAIL | 900.02 | 110.543 | 113.5063% | 未知（超时） |
| case116 | 历史 Agent 快照+ZZ | HALTED | FAIL | 15.20 | 0.0771277 | 0.3460% | 17417 |
| case116 | 历史 Codex 无工具包 | TIMEOUT | FAIL | 900.04 | 未验收/未知 | 未验收 | 未知（超时） |
| case116 | 本轮 Codex+工具 | TIMEOUT | FAIL | 900.03 | 未验收/未知 | 未验收 | 未知（超时） |
| case119 | 历史 Agent 快照+ZZ | COMPLETED | PASS | 73.21 | 0.0798317 | 0.1291% | 24460 |
| case119 | 历史 Codex 无工具包 | TIMEOUT | FAIL | 900.04 | 未验收/未知 | 未验收 | 未知（超时） |
| case119 | 本轮 Codex+工具 | TIMEOUT | FAIL | 900.01 | 未验收/未知 | 未验收 | 未知（超时） |

## 本轮观察

- case113：生成可读 native mesh/GF/PVD，但固定点 Max=110.5427 K、RMS=43.6655 K；最终 VTU 与 GF 也不一致。物理声明匹配、文件存在不能替代温度场验收。模型主要反复修改求解恢复和自己编写的解析验证代码。
- case116：经历 API 编译错误、段错误、检查条件误用、CG 非有限残差和不同求解策略尝试；到限时缺少 output/metadata.json，数值验收 INCOMPLETE。小系统探针运行成功不等于整例成功。
- case119：确实由工具证据驱动了 h/p 调整。表中三次 ZZ 来自实际计算，之后又尝试新网格并修复负 Jacobian、边界标签等问题；到限时未完成最终交付，缺少 metadata。

| case119 已完成的 ZZ 诊断 | 单元 | DOF | 阶 | ZZ 相对指标 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6315 | 1708 | 1 | 41.3212% |
| 2 | 50520 | 10996 | 1 | 42.3722% |
| 3 | 50520 | 77575 | 2 | 18.8341% |

ZZ 改善不能证明物理实现正确，也不能替代统一验收。三例均未走到规定的最终 review_result 自检阶段。

## 工具与预算核对

| 用例 | 工具进程请求 | MCP RPC | 原始源码未变 | 准备输入/工具副本未变 |
| --- | ---: | ---: | --- | --- |
| case113 | 91 | 0 | True | True |
| case116 | 73 | 0 | True | True |
| case119 | 92 | 0 | True | True |

进程请求包括编译、网格、求解和诊断子进程；doctor 会启动两个进程，不能把这个数当 LLM 请求数或独立修复次数。
case119 原生求解进程在 Codex CLI 超时后仍运行，已在最终清理时终止。该缺口已单列在 process_cleanup.json；不接受超时后产物作为限时内成功。原始 deadline evaluation.json 保持不变，case119 当前目录不能直接作为严格 900 秒结束快照重打分。
Codex 没有输出最终 turn usage，三例 tokens 均未知，不能计算完整 token 成本比例。

## 复现与限制

本轮使用一次性控制脚本：`/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/controllers/run_mcp_round_20261102.py`。它复用 setup/run_experiment/共同验收，只保留 Codex 执行臂，明确把准备但未运行的 Agent 目录标为 NOT_RUN。
标准双组入口为 `./run_comparison.sh case113 case116 case119 -k 1 --timeout 900 --codex-mcp`，会重新运行 Agent，和本轮仅重跑 Codex 的执行范围不同。
历史 Agent 2/3、历史无工具包 Codex 0/3、本轮工具组 0/3，都是开发用例单次试验；不能据此认定工具无效、架构因果优势或总体成功率。
模型别名为 ecnu-max，底层权重未核实；本机非严格读取隔离。没有把参考 GF、隐藏验收误差或 Agent DSL/代码生成器提供给 Codex 修复。
本轮未修改仿真流程、工具包或验收门槛；所有输入、工具副本和原始源码哈希均保持不变。

## 证据

[机器可读结果](/Users/ych/Desktop/GraduationProject/agent-mfem/docs/results/codex_mcp_real_comparison_20261102.json)
[批次汇总](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261102T144815Z_cad1ccee/SUMMARY.md)
[CSV](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261102T144815Z_cad1ccee/summary.csv)
[超时清理记录](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261102T144815Z_cad1ccee/process_cleanup.json)
[case113 原始验收](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/case113/20261102T144815Z_6ecd2798/evaluation.json)
[case116 原始验收](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/case116/20261102T150316Z_624afae3/evaluation.json)
[case119 原始验收](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/case119/20261102T151817Z_eaa255b9/evaluation.json)
