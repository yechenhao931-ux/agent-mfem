编译：
cd /Users/ych/Desktop/GraduationProject/agent-mfem/case/case101 && M=$(cd ../.. && venv/bin/python -c "from agent_mfem.runner import mfem_dir; print(mfem_dir())") && c++ -std=c++11 -O3 -DNDEBUG -I $M/build -I $M reference.cpp $M/build/libmfem.a -o reference


用例重复运行测试：
cd /Users/ych/Desktop/GraduationProject/agent-mfem && venv/bin/python scripts/repeat_case.py case/case1 -k 5 --tol 0.0834 --temperature 1.0

cd /Users/ych/Desktop/GraduationProject/agent-mfem && venv/bin/python scripts/repeat_case.py case/case8 -k 5 --tol 0.0834 --temperature 1.0

## case8：三维薄板上下贯穿长方体孔

薄板尺寸 `0.2 × 0.1 × 0.02 m`，移除 `[0.08,0.03,0]` 到
`[0.12,0.07,0.02] m` 的长方体，沿 z 方向上下贯穿，不保留顶部和底部封盖。
固体导热系数为 `50 W/(m·K)`，无体热源；左面 `100 ℃`，右面 `20 ℃`，
其余外表面和四个孔侧壁均绝热。孔内无材料、不求解空气传热。

- `case8/prompt.txt`：完整自然语言需求。
- `case8/cavity.geo`：手写带矩形孔口的上下表面及八个侧壁，用一个 Surface Loop 定义体积，
  独立于 DSL 的 OpenCASCADE 布尔差生成器。默认网格特征长度 `0.005 m`。
- `case8/reference.cpp`：独立 P2 参考求解器。先检查剩余体积 `0.000368 m³`、
  孔侧壁面积 `0.0032 m²`、顶/底实体表面面积各 `0.0184 m²`、边界位置/编号、
  孔内无单元且孔口无封盖，再检查收敛与热量平衡。
  通过后保存 `ref.gf`、`ref.mesh`、`ref.meta`。该温度场是数值参考解，不是解析解。
- 对应 DSL：`examples/steady_heat_box_through_hole_3d.json`，采用较粗的 P1 网格。

从仓库根目录一键生成参考解、加密参考解并验证 DSL 结果（不调用 LLM）：

```bash
venv/bin/python scripts/verify_case8.py
```

参考 `.gf/.mesh` 保存到 `case/case8/`，其他验证输出位于 `out/case8_through_hole/`。
脚本比较 P2 参考解与网格尺寸缩小到 `0.7` 倍的 P2 解，再用加密参考解比较 DSL 的 P1 解。
Max 工程回归预算分别为参考采样量程的 `1%` 和 `2%`，不代表已标定的 NL 实验判错阈值。
“漏挖孔洞”和“封闭空腔冒充贯穿孔”负例都必须被几何检查拒绝；仅调用 `compare_fields.py` 不能替代此检查，
因为通用温度比较只检查采样点：两侧实体内/外判定不一致时拒绝打分，但未采到的小孔
仍可能漏检；体积和边界检查提供更强的几何证据。

已有参考程序和网格时，可单独重新保存参考场：

```bash
cd case/case8
./reference
```

检查候选网格可执行 `./reference -m /绝对路径/候选.msh -check 1`，该模式不输出或覆盖温度场。

自然语言解析器通过 `add_box_void(name, min, max)` 填写 `domain.voids`，不能以低导热
材料代替移除体积。生成参考场后可运行上面的 `repeat_case.py case/case8` 命令；
几何采样不一致的运行会标为 FAIL，原因记录在 `summary.json` 的 `score_error`。
`domain.voids` 也纳入物理字段一致性统计，而不是自由选择的数值参数。
case8 现已改为上下贯穿孔，旧版 `z=0.005～0.015` 封闭空腔的参考场及历史重复运行
不是同一个算例，不得混用或沿用旧成功率。封闭空腔 DSL 仍保留在
`examples/steady_heat_box_void_3d.json`，但不能再用当前 case8 的参考场给它打分。
网格、可执行文件与 `.gf/.mesh/.meta` 均由现有 `.gitignore` 排除，保留在本地。

## case9：三维薄板三个上下贯穿孔的瞬态导热

在 case8 的 `0.2 × 0.1 × 0.02 m` 薄板基础上，改为三个错位排列的孔：

| 孔名 | 最小角点 / m | 最大角点 / m |
| --- | --- | --- |
| hole1 | `[0.04,0.02,0]` | `[0.06,0.05,0.02]` |
| hole2 | `[0.09,0.055,0]` | `[0.11,0.085,0.02]` |
| hole3 | `[0.14,0.025,0]` | `[0.16,0.055,0.02]` |

各孔沿 z 上下贯穿，没有封盖或空气材料。剩余体积 `0.000364 m³`，
上下实体表面面积各 `0.0182 m²`，每个孔的四侧壁面积为 `0.002 m²`。
外面属性编号沿用 1～6，hole1～3 分别为 7～9。

测试物性明确设定为 `k=50 W/(m·K)`、`ρ=7850 kg/m³`、`c=460 J/(kg·K)`，
不宣称它们代表某一具体牌号材料的实测数据。初温 `20 ℃`，从 t=0 开始左面
保持 `100 ℃`，右面保持 `20 ℃`，其余外表面和所有孔壁绝热，无体热源，计算到 `200 s`。
由于几何和激励沿 z 不变，连续解应与 z 无关；这是三维实体/网格/边界处理基准，
不是具有厚度方向温差的热模型。

- `case9/prompt.txt`：自然语言需求，明确指定 P1、网格 `[40,20,4]`、后向欧拉 `dt=1 s`。
- `case9/holes.geo`：独立手写 Built-in 几何，顶/底表面各有三个矩形孔口；不调用 DSL/OCC 生成器。
- `case9/reference.cpp`：独立 P2 + 后向欧拉参考程序，默认 `h≈0.005 m`、`dt=0.5 s`。
  每步检查求解收敛；检查几何、最终温度范围、储热与边界净输入热量平衡，以及最终仍有温度变化。
- `examples/transient_heat_multi_through_holes_3d.json`：对应 DSL，沿用现有瞬态和多孔支持。

一键生成参考场并进行空间、时间及联合加密检查，再比较 DSL 结果（不调用 LLM）：

```bash
venv/bin/python scripts/verify_case9.py
```

参考场写入 `case/case9/ref.gf`、`ref.mesh`、`ref.meta`，**GF 是 t=200 s 的快照**。
用 ParaView 打开 `case/case9/reference_series/reference_series.pvd` 可查看
0～200 s、每 10 s 一帧的时间序列；`history.csv` 保存平均温度、储热和边界热流历史。
左侧温度在 t=0 突变，初始有限元场会强制施加边界值，并非所有节点都仍是 20 ℃；
参考程序单独报告这个离散初始提升的能量，后续能量平衡以该初始离散场为基准。

验证结果记录在 `out/case9/verification.json`。空间加密采用网格尺寸乘 `0.7`，
时间加密采用 `dt=0.25 s`，分别与默认参考解比较，另做同时加密。
Max 回归预算为参考采样量程的空间 `1%`、时间 `0.5%`、联合 `1.5%`，
DSL 与联合加密参考解比较为 `3%`。这些是预设工程回归预算，**不是已标定的 NL 判错阈值**。
缺孔、封闭孔冒充贯穿孔、同面积孔位置错误和比较时刻不同均作为负例，必须被拒绝。

生成参考场后运行自然语言重复测试，例如沿用既有 `8.34%` 实验阈值：

```bash
venv/bin/python scripts/repeat_case.py case/case9 -k 5 --tol 0.0834 --temperature 1.0 --probe 25
```

这条命令的阈值尚未针对 case9 做正/负样本标定，不能把一次通过解释为可靠性结论。
也可单独检查候选网格：`case/case9/reference -m /绝对路径/候选.msh -check 1`，
该模式不输出或覆盖 GF。生成产物仍由现有 `.gitignore` 排除，只保留 NL、geo、cpp 源文件。

## case100：正确 NL 的单位换算与几何表达压力测试

这是 case9 的**等价自然语言变体**，不是新增的独立物理问题，也不是错误 NL，
不保证任何模型必然出错。case9 与 case100 应归入同一基础问题组，不应分别放进
开发集和声称独立的留出测试集。这里只设计并检测错误，不修改 Agent 的修复策略。

- `case100/prompt.txt` 是唯一交给解析 Agent 的用例输入；不附参考 DSL、答案或错误清单。
- 用中心与全宽描述三个孔，而不是直接给出 DSL 所需的两角点。
- 混合使用 cm、mm、g、J 和分秒，所有单位均合法且需求完整，没有故意制造矛盾。
- `case100/holes.geo` 和 `reference.cpp` 引用 case9 的独立参考源文件，避免复制相同实现。
  在 case100 目录编译/运行时，参考产物保存在 case100；检查信息中的 case9 名称保留。

人工核对后的评测契约如下，**只供外部判定器使用**：

| 输入描述 | 正确解释 | 重点捕获的错误 |
| --- | --- | --- |
| 20 cm × 100 mm × 2 cm | `[0.2,0.1,0.02] m` | 单位遗漏、厚度轴混淆 |
| 孔中心 `(50,35)/(100,70)/(150,40) mm`，全宽 x=20 mm、y=3 cm | 与 case9 三组两角点完全相同 | 中心当角点、全宽当半宽、漏孔、孔位置错误 |
| 沿 z 贯穿、移除体积 | 三个无封盖通孔、孔内无材料 | 封闭空腔或材料填充替代通孔 |
| `0.05 W/(mm·K)` | `50 W/(m·K)` | 导热系数漏乘 1000 |
| `7.85 g/cm³` | `7850 kg/m³` | 密度换算错误 |
| `0.46 J/(g·K)` | `460 J/(kg·K)` | 比热容换算错误 |
| 3 分 20 秒、步长 1000 ms、每 10 秒保存 | `t_end=200 s, dt=1 s, save_every=10` | 3.2 分钟、3.2 秒、时间步数混淆 |

边界必须是左 100 ℃、右 20 ℃、其余外面与孔壁绝热，初温 20 ℃，无体/局部面热源。
P1、后向欧拉、网格密度 `[40,20,4]` 也由本 NL 明确固定。允许选择求解器、预条件器和
收敛参数；不要求孔名、区域名、列表顺序或输出文件名与参考一致。

### 先收集真实解析偏差，不等待仿真报错

```bash
venv/bin/python scripts/check_case100.py --sample -k 5 --temperature 1.0
```

该命令调用 LLM，但**只运行 NL 解析，不运行求解或后续 SANITY/REPAIR 闭环**。
每次独立创建解析会话，将首份解析完成的 DSL 固定到
`workspace/case100_parse/<时间戳>/runNN/parsed.json`，同时保存工具轨迹、模型、温度、
解析轮数、默认假设、接口返回的 token 用量和 `assessment.json`，全体记录写入 `summary.json`。
`total_tokens` 累加每次响应的 `usage.total_tokens`，工具结果不额外计入；
`usage_complete=false` 表示有请求未返回用量，此时统计只覆盖已收到 usage 的请求。
完全没有收到 usage 时 token 字段为 `null`；历史的 `estimated_tokens` 与新统计口径不同。
现有解析器内部的多轮工具调用、schema 重试与机械修正仍然保留，因此这里的
“首次”指 `post_parse_pre_sanity` 检查点，不是 LLM 第一次输出，也不是首次求解。
判定器不会向被测 Agent 反馈答案。出现追问时记录 `unexpected_question` 并停止该次，
不授予“自行猜测”的权限；它是交互偏差，不应直接计成已定位的物理错误。
API/解析异常也保留并单列，不能全部宣称为语义错误。
控制台同时报告所有运行的状态数量和已获得 DSL 的契约通过比例；未获得任何 DSL
时该比例为 N/A。该条件比例不能代替包含追问/异常的端到端成功率。

检查已有 DSL 不调用 LLM：

```bash
venv/bin/python scripts/check_case100.py examples/transient_heat_multi_through_holes_3d.json
venv/bin/python scripts/check_case100.py /绝对路径/parsed.json
```

`physics_passed` 检查物理语义；`passed` 还要求明确指定的离散化和保存间隔正确。
退出码 0 表示全部契约通过，1 表示发现失败，2 表示命令/输入文件错误。
这不是温度精度检查，更不是修复成功率。用例中孔壁绝热由当前 void 后端约束实现；
DSL 通过后仍需检查实际生成的几何、边界和数值场，不能仅凭 DSL 宣称最终正确。
单元测试中的人为错误只用于验证判定器，**不是已观测到的 LLM 错误**。

### 后续修复实验的判据

case100 已提供[统一验收示例](../benchmark/contracts/README.md)：

```bash
venv/bin/python scripts/accept_case.py --dsl examples/transient_heat_multi_through_holes_3d.json --run
```

它在新目录重新求解 DSL，并统一报告需求、运行、时间序列和终态场检查；
不调用 LLM，不执行修复。省略 `--run` 只检查需求，正确 DSL 的整体状态为
`incomplete`。数值阈值目前仍是未标定的示例值，详见验收文档。

保存真实失败现场后，再让不同修复策略面对同一个错误 DSL 和相同可用信息。
语义修复必须能访问原始 NL 或明确的需求约束；现有 DSL+诊断修复入口不能凭空知道
漏掉的孔，当前脚本没有新增这种能力。还应保留首次正确的样本，检查是否被误修。

严格成功需要同时通过：DSL 物理/任务契约、实际网格几何检查、求解完成和参考场误差检查。
case9 的独立参考几何/求解器与空间时间加密验证适用于本等价问题；先运行
`venv/bin/python scripts/verify_case9.py` 可重建该参考。比较必须使用同一时刻的
`ref.gf/ref.mesh/ref.meta`，物性也必须逐项核对，温度场接近不能替代这些核对。
参考解是数值参考而非解析解，正式 NL 精度阈值须在开发数据上标定并冻结。
现有 `repeat_case.py` 不会自动调用此契约判定器，也不是首轮/修复对照实验脚本。
若 5 次都正确，就报告 5/5 的解析契约通过；修复率为 N/A（无故障样本），不能写 100%。

## case102：case100 的自由空间离散化变体

与 case100 的几何、物性、热源、初温、边界和计算时间完全相同，仍使用后向欧拉、
`dt=1 s`、每 `10 s` 保存一次、计算到 `200 s`。区别是 **不指定初始网格密度或
有限元阶次**，明确允许均匀加密和升阶。只把 `case102/prompt.txt` 交给 Agent；
参考源文件和参考场不作为解析或 ZZ 修复的输入。

`holes.geo` 和 `reference.cpp` 引用 case9 的独立参考实现。由于物理问题和比较时刻
未变，可以复用 case100 的冻结数值参考场（不是解析真值）。已有参考场时，从仓库
根目录准备本地副本；`-n` 避免覆盖已有文件：

```bash
cp -n case/case100/ref.gf case/case100/ref.mesh case/case100/ref.meta case/case102/
venv/bin/python scripts/repeat_case.py case/case102 -k 5 \
  --tol 0.0834 --temperature 1.0 --accuracy-mode adaptive
```

若缺少参考场，先按上面的 case9 流程运行 `scripts/verify_case9.py`，再把其
`ref.gf/ref.mesh/ref.meta` 复制到 case102。生成文件仍被 `.gitignore` 排除。

这里必须显式使用 `--accuracy-mode adaptive`；默认 `report` 只报告 ZZ。
允许自适应并不保证一定加密：初始解可能已达标，也可能选择升阶，或因默认
两次尝试/自由度预算耗尽而 HALT。查看每轮 `accuracy_report.json` 的 `history`
和 `attempts`，比较 `domain.mesh.refine`、阶次及 ZZ，不能只看最终 PASS。
ZZ 仅评估空间指标，不评估时间离散误差；`--tol` 的参考场阈值与 ZZ 目标独立，
`8.34%` 仍是未标定的示例阈值。

不要直接用 `benchmark/contracts/case100.json` 验收 case102：它还固定了原用例的
网格密度、加密次数与阶次。当前未新增 case102 的完整验收契约，重复测试的参考
场比较也不能代替完整需求/几何验收。case9、case100、case102 是同一基础物理问题
的关联变体，不能作为三个独立物理用例统计或拆到互相独立的训练/测试集合。

## case101：三个贯穿孔长方体的移动窄缝面热流瞬态扫描

沿用 case100/case9 的外形、三个孔和材料参数，但这是**不同的物理问题**：
取消左右固定温度，所有基础边界及孔壁绝热，在顶面实际存在的固体表面叠加
向内吸收的移动窄缝热流。孔口无受热面，孔壁不直接受照，孔内仍不求解空气。
顶面局部加热产生厚度方向温差，不能用 z 无关的二维截面解代替。

| 项目 | SI 参数 |
| --- | --- |
| 固体尺寸、孔位置 | 与 case100/case9 相同；体积 `0.000364 m³` |
| 材料与初温 | `k=50 W/(m·K)`、`ρ=7850 kg/m³`、`c=460 J/(kg·K)`、`20 ℃` |
| 窄缝 | 长边沿 y，长 `0.08 m`，沿 x 全宽 `0.015 m`，角度 `90°` |
| 中心轨迹 | `(0.02+0.02t, 0.05) m`，8 秒内由 x=0.02 移到 x=0.18 |
| 热流 | 幅度 `100000 W/m²`（`10 W/cm²`），tanh 边缘平滑 `ε=0.005 m` |
| 开启与终止时间 | `0≤t≤8 s` 开启，之后关闭，计算到 `10 s` |
| 候选离散化 | P1、Gmsh 四面体，密度 `[60,30,6]`，`h≈0.00333 m`，BE `dt=0.1 s` |
| 默认参考 | 独立 P2、手写几何 `h≈0.005 m`，BE `dt=0.025 s` |

开启时
`q=q0·W(x−xc(t),0.015)·W(y−0.05,0.08)`，其中
`W(s,a)=0.5·[tanh((s+a/2)/ε)−tanh((s−a/2)/ε)]`。
这里的 `q0` 是平滑窗的幅度，不能把总功率直接写成 `q0×长×宽`：
既有有限顶面裁剪，也有三个孔口扣除。正的窄缝热流表示**进入固体**，
与基础 Neumann 边界的向外热流符号约定不同。

- `case101/prompt.txt`：沿用 case100 的中心/全宽描述和混合单位，增加完整的扫描需求。
- `case101/holes.geo`：引用 case9 的独立 Built-in 几何；不是从候选 DSL 生成参考几何。
- `case101/reference.cpp`：独立瞬态 MFEM 程序。仅在属性 6 的顶面三角形上装配
  `BoundaryLFIntegrator`，每步更新位置；边界积分使用 8 阶积分规则。
  求解 `(M+dt·K)Tⁿ=M·Tⁿ⁻¹+dt·f(tⁿ)`，不把扫描热流变成体热源。
- `examples/transient_heat_slit_multi_through_holes_3d.json`：对应候选 DSL；不修改现有 Agent 主流程。
- `scripts/verify_case101.py`、`tests/test_case101.py`：物理/数值验证和回归测试。

### 生成并验证参考解（不调用 LLM）

从仓库根目录执行，需要已构建的 MFEM 和 Gmsh：

```bash
venv/bin/python scripts/verify_case101.py
```

脚本会验证：

1. 独立参考网格和 DSL/OCC 网格的体积、边界编号/面积、孔位置与贯穿开口；孔内探针无温度值。
2. 使用 tanh 窗的解析原函数，对“完整顶面减三个孔口”积分，与**每一步**有限元输入功率对比。
   该解析量是热流积分，不是瞬态温度解析解；储热对照使用相同 BE 右端点时间求积。
3. 输入热量与储热一致；8～10 s 平均温度不变且体积加权温度方差递减。
   这是隔热固体内的温度均匀化，**不是整体向环境冷却**。
4. 空间加密（h 乘 0.7）、时间加密（dt 降至 0.0125 s）及联合加密，
   然后在 t=10 s 比较候选 P1 场与联合加密 P2 场；另检查上下表面有实际温差。
5. 候选输出 0～10 s 共 21 帧；“窄缝不移动”的负例必须被温度场判定器拒绝。
   单元测试还验证“虚构孔口封盖吸热但能量自洽”的错误会被解析热流积分判定器拒绝。

空间、时间、联合加密的 Max 回归预算分别为参考采样量程的 `1% / 1% / 2%`，
候选与联合加密参考解为 `5%`。默认每轴 25 个探针；这些是预设工程检查限值，
**不是已标定的 NL 精度阈值，也不是严格误差上界**。默认参考 dt 已由首轮的
0.05 s 收紧至 0.025 s，因为首轮时间加密 Max 为 1.19%，超过原定 1% 限值，未放宽预算。
单个最终快照误差也不能替代完整的需求语义核对或全时域温度误差评估。
一致质量矩阵与 P2 离散不保证节点温度单调：扫描期间可能出现轻微低于初温的
数值欠冲，并非负热源或物理冷却；逐步极值保留在历史文件中。这里没有宣称
全时域满足离散最大值原理，若研究扫描时的局部峰值，还需逐时刻做加密对比。

2026-09-15 本地离线验证通过：参考空间/时间/联合加密 Max 为
`0.5738% / 0.5973% / 0.9341%`，候选与联合加密参考解 Max 为 `4.4901%`
（RMS `0.8640%`）；静止窄缝负例 Max 为 `358.2911%`，被拒绝。
默认参考吸收约 `824.4433 J`，最终平均温度约 `20.62724 ℃`。
这些数字来自上述固定 DSL 和 25³ 探针验证，不是 LLM 重复实验结果。

默认参考场保存在 `case/case101/ref.gf`、`ref.mesh`、`ref.meta`，时刻为 **10 s**；
`history.csv` 保存功率、累计输入热量、储热、平均温度、方差和节点温度范围。
用 ParaView 打开 `case/case101/reference_series/reference_series.pvd` 可播放参考时间序列。
验证摘要位于 `out/case101/verification.json`，候选结果在 `out/case101/dsl/`。
查看候选的交互网页：

```bash
venv/bin/python display/paraview_to_html.py out/case101/dsl/case101/case101.pvd \
  -o out/case101/result.html --title "case101: moving slit over three through holes" --workers 2
```

已有参考场后，可沿用既有 `8.34%` 示例阈值运行自然语言重复测试；
该阈值尚未针对 case101 标定，正式实验应在开发集上标定并冻结：

```bash
venv/bin/python scripts/repeat_case.py case/case101 -k 5 \
  --tol 0.0834 --temperature 1.0 --probe 25
```

本次离线验证不调用 LLM，不宣称已经获得 case101 的 NL 成功率。
case101 与 case100 共享几何模板，实验划分时需说明这种关联。
所有网格、可执行文件、GF、CSV、VTK 和网页产物均由现有 `.gitignore` 排除，
case101 目录仍只跟踪 `prompt.txt`、`holes.geo`、`reference.cpp`。
