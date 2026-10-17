# case111：求解后由 LLM 选择网格加密或升阶

case111 沿用 case110 的六片翅片散热器物理问题：一体铝质固体，底面向内
输入 30 W，其余全部暴露面以 h=50 W/(m²·K)、环境 25℃ 对流散热。
原 case110 保持固定离散要求；本例显式允许后续网格加密和有限元升阶。

## 输入与复现

- 自然语言：`case/case111/prompt.txt`
- 人工 CAD：`case/case111/geometry.geo`
- 初始 DSL：`examples/steady_heat_finned_sink_adaptive_3d.json`
- 独立物理审计入口：`case/case111/reference.cpp`
- 实验脚本：`scripts/run_case111_adaptive.py`

在仓库根目录执行；真实模型运行使用现有 `.env` 中的 ECNU 配置和额度：

```bash
# 真实自然语言解析 + 检测后的 LLM 决策 + 重算 + 离线审计
venv/bin/python scripts/run_case111_adaptive.py

# 跳过自然语言解析，仍由真实 LLM 决定精度动作
venv/bin/python scripts/run_case111_adaptive.py --dsl

# 仅验证初始求解和精度检测，不调用模型，不执行精度改进
venv/bin/python scripts/run_case111_adaptive.py --offline

# 只重做已有结果的离线审计，不重新调用模型或求解
venv/bin/python scripts/run_case111_adaptive.py --evaluate out/case111_adaptive_RUN
```

需要已编译 MFEM、Gmsh 和项目 venv。离线评分复用相同物理问题 case110 的
冻结 P2 数值参考 `case/case110/ref.mesh`、`ref.gf`；缺失时先运行：

```bash
venv/bin/python scripts/verify_electronics_cases.py --save-reference
```

不加载参考场也能进行精度决策；脚本仅在完整 Agent 流程结束后读取参考场评分。
参考程序与候选共用 MFEM 和 CAD；该参考是数值解，不是解析真值。

## 固定的实验设置

第一次求解使用 lc=4 mm、P1、`refine=0`。这是启动条件，不是后续离散约束。
`resolution=[13,10,5]` 仅为外部 CAD 网格的元数据。

- 相对 ZZ 空间指标目标：2%，沿用框架默认目标，不由 LLM 修改。
- 最多 5 次精度改进；最高 P4、最多 400000 自由度，单次运行超时 300 秒。
- 线性求解：CG + Jacobi，容差 1e-11，最多 10000 次迭代。
- 真实模型：配置中的模型别名，temperature 不发送，thinking disabled。
- 运行失败修复预算与精度预算分开；`llm_diagnose=False` 不会关闭精度决策。

最高阶次和自由度上限是资源预算；在预算内 h/p 两类动作均开放。
每次实验在首次 API 调用前写出 `protocol.json`，包括策略、模型别名及源码哈希。
原有工作区存在其他未提交改动，报告记录的是本次实际执行的文件版本。

## 如何触发

脚本复用 `build_flow()` 的实际流程，不伪造 DIAG，不预设模型的补丁序列。
只包装 RUN 节点以保存每次实际求解结果；原节点、路由、精度检查和补丁校验不变。

1. 自然语言解析生成初始 DSL，正常执行 SANITY 和求解。
2. 收敛且基本物理检查通过后，检查 ZZ 指标。
3. 超过 2% 时，将真实指标、候选动作、自由度、耗时和历史交给 LLM。
4. LLM 通过 `patch_dsl` 选择一次 P+1 或 `refine+1`；通过约束校验后自动采纳。
5. 重新生成 C++、求解并检查；达标、无合法动作、预算耗尽或停滞时退出。

当前 h 动作是 **MFEM 均匀细分导入的 Gmsh 网格**；没有实现 Gmsh 局部尺寸场。
Gmsh 的 `Mesh.ElementOrder=1` 描述几何网格，MFEM 的 H1 阶次可由精度分支提高。
所有物理条件保持不变；脚本另用固定物理审计程序核对体积、边界面积和 30 W 热平衡。

## 输出与判定

每次运行建立新的 `out/case111_adaptive_*/`：

- `protocol.json`：运行前冻结的设置和源码哈希。
- `llm.jsonl`、`llm.log`：真实请求、响应、补丁理由和 API token usage。
- `iterations/solve_00/` 等：每轮 C++、可执行文件、DSL、网格、GF、DIAG 和 ASCII PVD/VTU。
- `candidate/accuracy_report.json`：精度历史、动作理由及停止原因。
- `result.json`：流程状态、每轮参考差异、热平衡和导出检查。
- `pvd/case111_adaptation.pvd`：在 ParaView 中按改进轮次切换网格和温度。

合并 PVD 的 timestep 表示**改进轮次，不是物理时间**；保留整个运行目录，
PVD 相对引用 `../iterations/`。每轮自己的 `case111/` 文件夹也有独立 PVD。

`checks.actual_mesh_refinement`、`checks.llm_proposed_and_reran` 和
`checks.final_ZZ_satisfied` 分别报告真实网格细分、模型决策后重算以及最终达标。
HALT 或局部改善不能写成精度达标；脚本对未最终达标的在线实验返回非零退出码，
同时保留全部产物。离线模式的 DONE 仅表示 report 模式已完成，不表示 ZZ 达标。

ZZ 是恢复梯度的空间误差指示量，不是温度 RMS 或严格误差上界。
热平衡、参考温度差异和 ZZ 分别报告，不相互替代。
模型的理由文本也不作为数值事实：当前热点证据只有单元编号和指标，没有坐标，
不能据此验证模型对“误差集中在片间缝隙”等空间位置的判断；效果须以重算结果为准。

## 本地验证记录

初始离线运行：`out/case111_adaptive_a2bcjmlo/`。
初始 P1 自由度 1189，ZZ=20.2112302210%，高于 2% 目标；收敛、独立物理审计
和 ASCII PVD 读取均通过。该运行零 API 调用，不计为 LLM 自动加密实验。

预检中另有人工指定阶次/细分的本地数值试算，保存在
`out/case111_preflight_a2f3bkbf/`；它们不属于真实模型决策轨迹。
其中 P5 + 一次细分的运行超过 300 秒，最终实验因此采用 P4 和 400000 DOF 上限。
这是一例开发演示，不能据此宣称跨算例成功率或相对传统 AMR 的效率优势。

## 2026-10-17 真实模型运行

运行目录：`out/case111_adaptive_ntczf7v1/`。
完整可追溯摘要：[case111_adaptive_run.json](results/case111_adaptive_run.json)。
真实解析生成的物理条件与人工输入一致，初次求解保持 P1、refine=0。

| 轮次 | 实际 LLM 动作 | 阶次 | 均匀细分次数 | DOF | ZZ 指标 | 相对冻结 P2 的最大采样差异 / K |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 初始求解 | 1 | 0 | 1189 | 20.2112% | 0.128960 |
| 1 | 升阶 | 2 | 0 | 6915 | 10.4787% | 0.030590 |
| 2 | 升阶 | 3 | 0 | 20530 | 6.4312% | 0.015665 |
| 3 | 均匀网格细分 | 3 | 1 | 142219 | 4.0416% | 0.020989 |
| 4 | 升阶 | 4 | 1 | 324225 | 3.1545% | 0.022441 |

已真实触发网格加密：四面体数量由 3351 增至 26808。最终状态为
`HALT: accuracy_no_action_within_budget`，没有达到 2% ZZ 目标。
P4 达到阶次上限；继续均匀细分的预测开销超过 400000 DOF，故停止。
不能将本次运行写成“精度达标成功”，也没有放宽目标或修改热负荷。

Agent 阶段约 192 秒（含解析、求解与决策，不含后续独立审计），
7 次 API 调用，共 44054 token（输入 42022，输出 2032，API usage 全部可用）。
P4 + 一次细分的最后一轮约 108.5 秒；相比之下 P3 + 一次细分约 14.2 秒。
模型动作不保证成本最优，末两轮相对冻结 P2 的采样差异也未继续下降。
ZZ 与参考温度差异是不同指标，且冻结 P2 本身有离散误差，不能将它视作真值。

五轮均通过固定物理审计，最大相对热量不平衡约 1.23e-12。
全部 VTU DataArray 是 ASCII；每轮抽查 37 个导出点，与 GF 的差异小于 1e-4 K。
`pvd/case111_adaptation.pvd` 包含五个改进轮次；另有各轮独立 PVD。
case111 的参考 C++ 入口已实际编译并审计最终场；人为加 10 K 的负例被拒绝。

### 本次发现并修复的场回读问题

首次后处理使用 `Mesh(mesh_file)`，MFEM 默认 refinement marking 会重排
四面体局部顶点；直接接着加载已有高阶 GF 时，这会破坏场与网格的对应。
`tools/probe_field.cpp` 以及 `tools/electronics_reference.cpp` 的已有场审计路径
现改为保持原网格排序；参考程序新建求解的网格路径保持原行为。

未修改求解场、LLM 日志、模型决策或热平衡阈值。只重新执行离线评分；
旧 `result_before_reaudit_*.json`、原失败 `audit/run.log` 均留在运行目录。
原 `protocol.json` 记录在线运行版本，新 `result.json` 另外记录评估代码哈希。
历史其他 case 的报告未自动重写；高阶四面体旧评分应使用修复后的工具重新核查。

在细分四面体网格上投影可精确表示的三次多项式后，旧回读方式在 P3/P4
分别产生 0.5562 / 0.94425 最大采样误差；修复后分别为 1.33e-14 / 5.33e-15。
此回归保存在 `out/tet_reload_regression_aq_o99ud/`，并加入 `tests/test_probe.py`。
本次 31 项精度测试、9 项场采样测试、2 项 case111 约束测试均通过；
case109 的真实 MFEM 热负荷回归也通过，仍按其固定网格要求报告 ZZ 未达标。
