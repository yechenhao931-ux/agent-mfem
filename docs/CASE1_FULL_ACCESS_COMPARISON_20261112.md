# case1 真实双组测试：完整本地权限（2026-11-12）

命令：在 `codex-deepseek` 运行
`./run_comparison.sh case1 -k 1 --timeout 900 --codex-mcp`。
两组使用相同原始需求、`ecnu-max` 服务别名、关闭思考、统一验收契约。
Agent启用DSL填写快照和ZZ；Codex为封装7 / `codex_mfem_mcp_v3`，提供MFEM MCP工具。
Codex权限为用户要求的`danger-full-access`、`approval_policy="never"`、
`approvals_reviewer="user"`。没有使用替代审批模型。

| 项目 | Agent-MFEM | Codex + MCP工具 |
| --- | --- | --- |
| 执行 | 完成 | 900秒超时 |
| 整体共同验收 | PASS | FAIL：仅execution.completed失败 |
| 物理声明 / 输出 / 数值验收 | 均PASS | 均PASS |
| 执行与清理耗时 | 14.7128秒 | 900.267秒 |
| 完整token用量 | 18,854 | 未返回完整用量 |
| 单元数 / DOF | 1,024 / 4,225 | 4,800 / 19,481 |
| 有限元阶次 | 2 | 2 |
| 固定物理点RMS | 3.96897e-9 K | 2.56016e-11 K |
| 固定物理点Max误差 | 1.73481e-8 K | 6.20162e-11 K |

两组都以相同的1,681个物理点与独立解析参考比较，阈值为参考采样量程的2%。
该阈值是冻结的项目工程设置，尚未标定。原生GF和VTK/PVD输出均通过对应检查。
误差都已非常小，不据此声称Codex具有有意义的精度优势。

## 运行中实际发生的事

- Agent的ZZ检查触发一次精度改进，最终使用二阶有限元，空间指标满足目标。
- Codex实际调用72次MFEM MCP工具。34次编译中4次失败；30次程序运行中19次非零退出、11次成功。
  这些是工具调用次数，不能直接等同于独立缺陷数或有效修复轮数。
- 19次非零运行包括：1次无法打开残差输出文件，15次输出`RELOAD_CHECK_FAIL`，
  2次SIGABRT、1次SIGSEGV。不能将其描述为19次线性求解器不收敛。
  旧版本场文件未逐次冻结，不能用最终正确GF倒推每一次早期回读检查是否误报。
- Codex已经生成满足当前数值要求的产物，后续仍多次修改、编译和运行，没有在限时内完成交付。
  最终未调用`review_result`，控制器在900秒停止任务。整体FAIL来自超时，不是最终GF误差超限。
- 代理178次上游HTTP请求均为200，其中173次模型请求为`ecnu-max`；没有审批模型请求、401或协议适配错误。
- 两组进程清理均完成，残留进程0，代理已关闭。源代码快照与契约未在运行期间改变。
  未在停止后修改候选源码或重新运行求解器。
- Codex没有返回完整turn用量，token记为未知；不能当作0或用请求次数估算。

## 证据

- 本轮报告：`codex-deepseek/workspace/comparison_two_arm/case1/20261112T083404Z_2c78f017/REPORT.md`
- 原始结果：同目录`results.json`、`manifest.json`。
- 批次汇总：`codex-deepseek/workspace/batches/20261112T083404Z_0cf4b5d2/`中的
  `SUMMARY.md`、`summary.json`、`summary.csv`。
- Codex原始事件和MCP调用：`codex-deepseek/workspace/case1/20261112T083404Z_6f65bc88/`。
- 可追溯摘要与产物哈希：[结果JSON](results/case1_full_access_comparison_20261112.json)。

本轮说明关闭审批后的真实工具链已打通，同时暴露Codex完成判定和交付循环的问题。
这只是一个开发用例、每组一次测试；提示、工具与API不同，本机也没有严格读取隔离，
不能直接作为架构因果优势或整体成功率的统计证据。旧受限组结果保留，不能与本组无区分合并。
