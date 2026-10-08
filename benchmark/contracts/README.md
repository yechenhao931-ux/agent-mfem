# 统一用例验收：case100 示例

这是外部评测工具，不是 Agent 提示词、修复工具或新的 Pipeline 节点。
第一版只提供 case100 契约，面向当前 DSL 后端。它把需求检查、运行检查和
终态场比较放进同一种报告；不要求不同问题采用相同误差阈值。

## 1. DSL 需求验收（不运行仿真）

在仓库根目录执行：

```bash
venv/bin/python scripts/accept_case.py \
  --dsl examples/transient_heat_multi_through_holes_3d.json
```

也可以将路径换成一次 Agent 输出的 `parsed.json` 或 `healed.json`。
此模式不调用 LLM、不编译、不求解。正确 DSL 的需求检查通过，但整体为
`incomplete`，因为执行、输出时间序列和数值检查尚未执行。
发现错误字段则为 `fail`，并逐项列出实际值与期望值。

## 2. 完整示例验收（重新求解该 DSL）

需要 MFEM、Gmsh，以及独立参考场 `case/case9/ref.gf/ref.mesh/ref.meta`。
case100 与 case9 是同一物理问题，因此共享参考解。
参考文件缺失时，先运行 `venv/bin/python scripts/verify_case9.py` 生成和验证；
验收程序不会自动覆盖或重建参考场。

```bash
venv/bin/python scripts/accept_case.py \
  --contract benchmark/contracts/case100.json \
  --dsl examples/transient_heat_multi_through_holes_3d.json --run
```

`--run` 在新目录重新执行指定 DSL，不调用 LLM、不自动修改或修复 DSL。
它评价该快照在当前后端下的表现，**不是追认历史 Agent 运行结果**。
若需求已不满足，则跳过求解、保留失败证据，避免浪费计算。
若需要测试故障恢复，仍使用独立的故障注入实验，不能把本命令当作修复入口。

完整模式检查：

1. **需求**：SI 单位下的板尺寸、三个孔的两角点、有效材料区域、初温、边界、
   热源、终时、明确指定的离散化与保存间隔。孔名、孔列表顺序、输出名称和
   未固定的求解器配置不要求与参考一致。
2. **执行**：编译/运行完成、所有时间步求解收敛、最终温度有限、实际终时为 200 s。
3. **输出**：实际 PVD 包含 0～200 s、间隔 10 s 的 21 帧，引用的 PVTU/VTU 文件存在。
4. **数值**：双方场文件均明确声明 t=200 s；25³ 探针上的实体覆盖一致；
   最大温差除以参考采样温度范围不超过 0.0834，同时记录 RMS、最大误差及位置。

**0.0834 是沿用现有重复测试的示例阈值，尚未标定。** 报告固定显示
`threshold_status=engineering_demo_not_calibrated`。示例通过只说明满足这份契约，
不代表已经获得正式论文成功率，也不是全时域或全部几何性质正确的证明。
完整几何/孔壁属性及空间时间加密验证仍见 `scripts/verify_case9.py`。
不要根据测试集结果事后放宽阈值；修改契约会改变哈希，应作为另一版评测条件。

2026-10-04 本地示例验证：固定的示例 DSL 通过 41 项检查；计算 200 个时间步，
输出 21 帧。终态归一化 Max 误差约 `1.50584%`，RMS 约 `0.20718%`，
最大绝对温差约 `1.16456 K`。这是已有 DSL 的重新求解结果，不是新的 LLM 实验。

## 3. 契约和报告

`case100.json` 的 `requirements` 使用字段路径：普通对象用点号访问，数组用数字下标。
另外提供三个派生量：`domain.void_boxes`（排序后的孔两角点，不包含名字）、
列表的 `.count`、`output.interval_seconds`（dt × save_every）。
`equal` 使用小数容差比较；`one_of` 允许等价表示，例如材料区域可以是背景区域，
也可以显式覆盖整个板。此处是有效 DSL 的契约，不要求输入文本显式写出所有默认字段。

参考路径相对契约文件解析，CLI 中的 DSL 路径相对当前工作目录解析。
所有运行产物在 `workspace/acceptance/run_*/evaluation/`，不进入 Git：

- `contract.json`、`input.json`：此次采用的原始快照。
- `report.json`：契约与输入 SHA-256、检查结果、局限说明；完整运行后附场文件哈希。
- `run_report.json`：真实编译/运行报告（仅完整模式）。
- `run/`：重新生成的代码、网格、解和时间序列（仅完整模式）。

每项检查均有 `name/category/status/required/expected/actual/message`。
四种整体状态及退出码：

| 状态 | 退出码 | 含义 |
| --- | ---: | --- |
| pass | 0 | 全部必要检查执行并通过 |
| fail | 1 | 至少一项已执行检查不合格，且没有评测错误 |
| error | 2 | 输入文件、参考证据、检查器或运行环境出现问题；保留已获得的其他结果 |
| incomplete | 3 | 尚有必要检查未执行，已执行检查无失败或错误 |

聚合优先级为 `error > fail > incomplete > pass`。缺参考文件、缺时间元数据不冒充
数值不合格；实体采样覆盖不一致和超出误差阈值是检查失败，不冒充工具故障。
通过 DSL 检查不代表原始文本的每项信息都已显式提取；本版本也不验证历史调用轨迹。

原 `scripts/check_case100.py` 保留原 CLI 和报告结构，但期望值已改为读取同一份
`case100.json`，避免两套标准漂移。它仍然是需求检查工具，`passed` 不是完整验收通过。

这不是跨任意仿真后端的通用协议。后续新增用例时优先复用字段、运行、场比较检查；
只有确实出现不同验证需求时才增加新的检查器。
