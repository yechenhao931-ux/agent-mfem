# 真实修复实验暴露的问题与修正

本次修正对应 [修复前实验报告](CASE115_REAL_LLM_COMPARISON_20261027.md)。
原始十次实验、API日志和统计没有改写。本次验证不调用远程模型，不作为修复后的LLM成功率。

## 修正内容

- `dsl/render.py`：将BiCGSTAB生成类名改为MFEM 4.8的 `BiCGSTABSolver`。
  稳态和瞬态共用该映射。
- `result_review.py`：求解器动作携带网格字段时，明确报告 `mesh_resolution` 冲突，
  指示省略或置null；需要修改网格应在允许时使用 `repair_mesh`。
  工具schema字段说明和系统提示同步注明各动作的参数约束。
- 每次请求显式提供 `allowed_evidence_ids`。引用历史需使用 `E_attempt`，轮次写在理由中。
  无效ID反馈实际错误ID和可用列表；不自动把 `history:round0` 猜测映射到其他证据。
- 证据引用错误、动作字段冲突与其他无效补丁一样，进入预算内的提案纠正。
  保留原始提案和拒绝原因，消耗审阅次数，不修改DSL、不重复求解。
  持续错误仍在审阅预算耗尽后停止；未经数值验证的接受依旧被禁止。

## 验证

完整测试集通过：`venv/bin/python -m unittest discover -s tests`，305项测试，86.35秒。

`tests/test_review_protocol.py` 使用模型响应替身重现真实实验中的两种错误，
验证“拒绝 → 明确反馈 → 正确提案 → 求解 → 接受”，并检查重复错误预算耗尽和接受动作携带补丁的约束。

`tests/test_solver_render_runtime.py` 在本机MFEM构建上编译运行CG、GMRES、BiCGSTAB的
稳态及瞬态小问题，稳态额外与线性解析温度场比较。还检查case115的BiCGSTAB候选能进入运行阶段。

单独重放旧实验 `run02_solver_only/review/solve_02/dsl.json`：

| 项目 | 修正后 |
|---|---|
| 物理、网格、求解器参数 | 与旧候选完全相同 |
| 编译 | 成功 |
| 执行阶段 | done，正常输出诊断 |
| 迭代次数 | 5000 |
| 求解器收敛 | false |
| 独立相对残差 | 9.45115e-7 |
| 代数验收 | 未通过，阈值仍为1e-8 |

这消除了编译缺陷，但没有把数值失败改写为成功。重放产物保存在
`out/case115_bicgstab_fix_tid4r7h6/`。下一轮真实LLM对照需要创建新实验目录，
不能续用旧版本协议或混算修复前后的成功率。
