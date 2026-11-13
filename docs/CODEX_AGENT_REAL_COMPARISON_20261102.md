# Agent-MFEM / Codex + ECNU 真实双组试运行（2026-11-02）

同一原始 NL，case113、116、119，每组各一次，共六次真实端到端运行。每组墙钟上限 900 秒。
共同验收：Agent 2/3 通过；Codex 0/3，三组均超时。本次不是单元测试、目录适配模拟或旧结果回放。

| 用例 | 组别 | 执行 | 共同验收 | 秒 | 最终 Max/量程 | RMS/K | API/CLI tokens |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| case113 | Agent 快照开启 | COMPLETED | PASS | 16.59 | 0.1974% | 0.00587831 | 19278 |
| case113 | Codex + ECNU | TIMEOUT | FAIL | 900.04 | 0.0110% | 0.000264533 | 未知（超时） |
| case116 | Agent 快照开启 | HALTED | FAIL | 15.20 | 0.3460% | 0.0524503 | 17417 |
| case116 | Codex + ECNU | TIMEOUT | FAIL | 900.04 | 未验收 | 未知 | 未知（超时） |
| case119 | Agent 快照开启 | COMPLETED | PASS | 73.21 | 0.1291% | 0.0333532 | 24460 |
| case119 | Codex + ECNU | TIMEOUT | FAIL | 900.04 | 未验收 | 未知 | 未知（超时） |

## 结果解释

- case113：Agent 从 P1 升到 P2，一次精度补丁后 ZZ 从 7.88% 降至 1.07%，外部验收通过。Codex 最终 GF 更精确，但到 900 秒未结束，且 PVD 以重复关闭标签开头，XML 解析失败；不能称为完整交付通过。
- case116：Agent 的物理声明、最终 GF 和输出通过，但 1 s Max 为 1.7974 K，超过 0.5 K 过程门槛。需求保护正则把“不变的前提下加密、升阶”误判为禁止改进，两个动作均被锁定，故 HALT。Codex 先处理边界标签、再处理可视化网格和收敛自检，到限时仍缺少最终 metadata，未进行完整数值评分。
- case119：Agent 由 LLM 从白名单中两次选择升阶 P1→P2→P3，并实际重算。最差 ZZ 从 40.33%→6.85%→1.52%，最终场和关键帧均通过。Codex 经 API 编译错误修复后，持续遇到 SparseMatrix::AddMult 运行崩溃，启用 ASan/UBSan 排查，到限时仍未完成交付。
- Agent 的三次精度补丁属于 ZZ 驱动的受限 LLM 精度改进。编译/运行故障 repair_attempts 均为 0，不能把这些补丁说成三次编译故障自愈。
- Agent 共 9 次模型请求，完整 usage 共 61,155 tokens。Codex 三组未形成终止 turn usage，tokens 均未知；不能计算完整 token 成本比例。

## 可复现信息与限制

入口命令：`cd /Users/ych/Desktop/GraduationProject/codex-deepseek && ./run_comparison.sh case113 case116 case119 -k 1 --timeout 900`。
Codex CLI 0.152.1，Python 3.10.11，Gmsh 4.15.2-git，本地 MFEM 4.8。两边请求 ecnu-max 别名，temperature 均省略；底层模型权重与两种协议默认值未独立核验。
Agent 开启 DSL 快照与 adaptive ZZ；Codex 使用封装版本 3，自行编写 C++、编译和运行。每例先 Agent 后 Codex，串行执行，未设 token 硬上限。
三例均是开发问题，每组仅一次，不能据此宣称稳定的总体成功率、统计显著优势或固定加速比。
两边保存的 NL 哈希相同，已核对每例 69 个源码/封装文件，均未变化；候选产物哈希在测试结束后再次核对。
访问边界仍是提示词约束，未建立严格读取隔离；case113 的 Codex 还观察到将临时源码复制到 /tmp，单列为协议偏离，未事后用它改变数值门槛。
该批次返回码 1、状态 completed_with_failures，表示六轮已结束且存在失败，不表示批处理仍在运行。

## 证据

[精简机器可读结果](results/codex_agent_real_comparison_20261102.json)
[原始批次汇总](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261102T085643Z_e0118208/SUMMARY.md)
[原始 CSV](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/batches/20261102T085643Z_e0118208/summary.csv)
[共同验收标准](COMMON_ACCEPTANCE.md)
