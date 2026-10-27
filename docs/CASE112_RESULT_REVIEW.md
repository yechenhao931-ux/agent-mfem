# case112：程序已收敛，结果审阅仍触发求解器设置修复

本例实现了一个可复现的**结果审阅 → 求解设置修改 → 重算 → 再验收**闭环。
它故意给第一次试算设置宽松容差，属于受控故障注入；不是自然发生故障的成功率实验。

## 运行

在仓库根目录执行：

```bash
# 自然语言 → 求解 → LLM 结果审阅；独立测评两次，两个 LLM 环节均使用 temperature=1.0
venv/bin/python scripts/repeat_case.py case/case112 -k 2 --tol 0.0834 --temperature 1.0 --llm-result-review

# 零 API 调用：真实 MFEM 求解 + 明确标记的固定规则对照
venv/bin/python scripts/run_case112_result_review.py --offline

# 使用现有 .env 模型配置：真实 LLM 结果审阅、选择修改、再次审阅
venv/bin/python scripts/run_case112_result_review.py --llm
```

默认等同于 `--offline`，不会意外使用模型额度。`--llm` 会将案例 DSL、冻结的验收
条件、实际数值诊断和此前决策发给配置的服务；工具/接口失败会明确停止，没有规则兜底
冒充 LLM 成功。每次创建新的 `out/case112_review_*/`。

独立脚本从固定 DSL 开始，以隔离结果审阅能力；`repeat_case.py` 则保留自然语言解析。
主要入口：

- 自然语言：[prompt.txt](../case/case112/prompt.txt)
- 初始设置：[steady_heat_result_review_3d.json](../examples/steady_heat_result_review_3d.json)
- 可复用审阅循环：[result_review.py](../agent_mfem/result_review.py)
- 实验脚本：[run_case112_result_review.py](../scripts/run_case112_result_review.py)
- 独立解析参考及场积分审计：[reference.cpp](../case/case112/reference.cpp)

新增审阅现已接入主 Flow：`RUN → RESULT_REVIEW → PHYS_CHECK → ACCURACY_CHECK`。
`repeat_case.py` 通过 `--llm-result-review` 显式开启；不加开关沿用原有流程。
它直接使用项目现有的 DSL renderer、MFEM 编译运行器和物理检查。

每次测评先由 LLM 解析需求，复用首次求解的真实结果做审阅，避免重复执行首次求解。
审阅需要修改时，在独立目录重算并保留前后结果；通过后再进入原有 ZZ 检查。
默认每次测评最多两次审阅修复（包含后续空间加密后的再次审阅，不按网格轮次重置）。
`--review-max-repairs` 可设置这一预算，`--review-residual-tol` 可在运行前设置独立残差
阈值；默认 1e-8。`--tol` 只控制事后的参考误差判定。当前审阅支持稳态，瞬态开启
该开关会明确停止，不会静默跳过后仍报告审阅通过。

每次运行的 `runNN/` 内新增：

- `result_review_llm.jsonl/.log`：审阅模型的请求、回答和 API token；与解析日志分开。
- `result_review_report.json`：审阅状态、次数、修改和停止原因。
- `result_review/cycle_00/solve_00/`、`solve_01/`：该网格上审阅前后独立保存的 C++、DSL、
  GF、mesh、ASCII PVD 和数值证据。后续空间改动进入 `cycle_01/`。
- 原有 `healed.json`、根目录 GF/PVD 和参考评分对应最终选定的场；审阅未通过时保持 HALT，
  即使保留了此前较好候选，也不将它误报为成功。

`summary.json/report.json` 记录 `result_review_status/calls/repairs/usage/history` 等字段；
终端单独报告审阅结果，**总 token 已包含审阅 token**，不要再次相加。
两次测评的模型、温度、历史和修复预算互相独立。模型可能在解析阶段就给出严格的
求解设置，因此自然语言测评未必每次都需要修复；应看审阅请求数，不能把“修复 0 次”
等同于“没有调用审阅模型”。固定 DSL 的独立脚本仍用于稳定复现故障触发。

此入口已通过真实 MFEM 的双次 CLI 联调，模型部分使用测试替身，未据此宣称已完成
ECNU 多次成功率测评。接口异常、假接受、预算限制和用量缺失另有回归覆盖。

### 使用原有 repeat_case.py 时的参考解准备

`repeat_case.py` 要求参考文件直接位于案例目录，名称为 `ref.mesh` 和 `ref.gf`。
先用以下命令编译并生成解析参考及 ASCII PVD，不调用模型：

```bash
venv/bin/python scripts/run_case112_result_review.py --prepare-reference
venv/bin/python scripts/repeat_case.py case/case112 -k 2 --tol 0.0834 --temperature 1.0 --llm-result-review
```

第二条命令保留原有自然语言主流程，并通过开关启用新增结果审阅；去掉开关可作原流程对照。
`--tol 0.0834` 是参考采样量程的 8.34% 误差阈值，不是求解器容差或真实残差阈值。
最初版本仅在独立实验输出目录生成 `reference.mesh/reference.gf`；现已统一新生成文件
为 `ref.mesh/ref.gf`，旧实验文件保留原名。

## 为什么它能稳定触发

物体为 100 × 40 × 10 mm 均匀导热板，导热系数 50 W/(m·K)，无体热源。
左端 100°C、右端 0°C，其余四面绝热。固定 32 × 12 × 4 六面体、P1，2145 个自由度。
初始 CG 无预条件器，`tol=0.05`、`max_iter=300`。

初次求解会正常结束，`converged=true`，温度仍在 [0,100]°C 内。
仅检查运行完成、内部收敛标志和温度范围，会放过它。

新增稳态诊断在恢复有限元场之前，独立计算消元系统的 `||Ax-b||₂` 和 `||b||₂`。
审阅使用固定的 `||Ax-b||₂/||b||₂ ≤ 1e-8`；零 RHS 时改用固定绝对残差 `≤ 1e-10`。
这些是问题的验收要求，与第一次试算用的求解器停止容差分开保存。
因此，即便求解器按自身设置正常停止，外层验收也能指出代数求解仍不充分。

真实模式中，LLM 看到当前参数、独立残差、内部范数、温度范围、自由度和约束数，
通过 `submit_result_review` 选择接受、停止或修改求解设置。
脚本没有预先给模型写好下一轮补丁，也不强制改用 GMRES；保留 CG、只收紧容差也合法。

## 已完成的本地规则对照

2026-10-18 运行目录：`out/case112_review_d3ifuv4m/`。
这是**真实 MFEM + 固定规则，0 次 LLM 调用**，不是模型决策的实测结果。
机器可读摘要见 [离线实测记录](results/case112_result_review_offline.json)。

| 指标 | 初次试算 | 固定规则修改后 |
| --- | ---: | ---: |
| 求解器 | CG / none | CG / Jacobi |
| 停止容差 | 0.05 | 1e-11 |
| 最大迭代数 | 300 | 1000 |
| 实际迭代数 | 29 | 38 |
| 求解器报告收敛 | 是 | 是 |
| 独立相对残差 | 2.649883% | 4.699192e-12 |
| 中心温度，参考 50°C | 27.007794°C | 49.999999999983°C |
| 1331 点最大温度误差 | 29.904493 K | 8.364509e-11 K |
| 全域积分 RMS 温度误差 | 17.519001 K | 1.592300e-11 K |

10 项实验验收全部通过，包括健康输入不修复、初次错误场被解析验收拒绝、重算结果
通过、所有轮次物理及网格保持不变。另有 9 项新测试和 57 项相关回归测试通过。
本地规则闭环约 3.08 秒；含健康对照、旧基础检查对照与参考审计约 8.26 秒。
这不是 LLM 的耗时数据，也不构成相对通用 Agent 的优势证明。

旧流程对照显式关闭了 ZZ/空间自适应，只比较“程序完成 + 基本物理检查”。
没有声称当前完整 Agent-MFEM 的 ZZ 分支一定会漏掉这个错误。
本例强调：空间误差评估之前，应先把代数系统解充分，避免混淆两类误差。

## 参考值与输出

解析解 `T(x,y,z)=100-1000x`，其中 x 单位为米。中心温度 50°C，x 向热流密度
50000 W/m²，通过端面的热功率 20 W。这一线性解可由当前 P1 空间表示，因此本例
无需网格加密即可消除注入的代数误差。

参考公式、参考场、采样误差和积分误差只在审阅循环结束后使用，未提供给模型。
Python 在固定 1331 个物理位置验收，独立 C++ 使用解析函数积分计算 RMS 误差；
两者阈值均固定为 1e-4 K。小代数残差并不能普遍证明真实温度误差小，本例的结论
还依赖这个独立参考审计。

每次输出包含：

```text
protocol.json                     模型/模式、文件哈希和冻结策略
review/contract.json               不可变的物理/离散设置与验收要求
review/review.json                 全部轮次、决策、接受/回退位置
review/solve_00/                   初次 C++、二进制、DSL、mesh/GF、日志、PVD
review/solve_01/                   修复后重新生成并运行的产物
healthy_control/                  严格容差下无需修复的对照
completion_baseline/              关闭空间检查的旧基础检查对照
reference/                        独立 C++、解析参考 GF/mesh/PVD
pvd/case112_review.pvd             把各轮结果串起来的 ASCII ParaView 集合
llm.jsonl / llm.log                模型调用记录（离线模式为零调用）
result.json                       独立参考验收和汇总
```

PVD 的时间编号代表**修复轮次，不是物理时间**。它引用同一运行目录下的各轮文件，
移动结果时保留整个运行目录。每轮导出会检查 ASCII、引用完整性和 GF/PVD 温度一致性。

## 范围和防误修

只开放当前构建可用的 CG/GMRES/BiCGSTAB、none/Jacobi、收紧容差和迭代预算调整。
几何、物理、网格、阶数和验收阈值不能通过工具修改；无效补丁、重复配置、放宽容差、
超迭代上限会被拒绝，并在剩余审阅预算内要求重新提案，不重复求解。
模型未经数值验证的“接受”会停止。候选独立保存；残差退化/运行失败时恢复此前最佳
有效配置，带上失败证据继续审阅；回退本身不代表验收通过。预算耗尽仍然停止。

当前实现只处理稳态代数结果审阅，没有实现通用网格错误诊断或局部重网格。
它也不是完整热量审计；`accepted` 的范围明确限于代数验收和基本物理检查。
案例额外通过解析参考审计，才计为实验成功。正常模型调用不会发送隐藏参考解。
