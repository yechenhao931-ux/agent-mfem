编译：

当前本地评分使用 v2 参考场。各例的重建参数、历史评分版本与逐例验证数据见 [参考解 v2](../docs/REFERENCE_PRECISION_V2.md)。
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

## case103 / case104：材料产热-对流耦合与二维瞬态冷却

这两例均不指定初始网格密度或 H1 阶次，明确允许均匀加密和升阶。
`prompt.txt` 是唯一交给解析 Agent 的输入；`reference.cpp`、示例 DSL 和下面的
解析表达式仅用于外部评测，不能注入 Agent 的解析或 ZZ 修复上下文。

| 用例 | 物理场景 | 重点检查 |
| --- | --- | --- |
| case103 | 双材料板，左层体产热，左侧定温、右侧对流、上下绝热 | 分区热源、界面温度/热流连续、Robin 不能误解成定温 |
| case104 | 均匀热板从 100 ℃ 开始、四条边均保持 20 ℃，冷却至 100 s | 真正的二维温度变化、四边约束、初始边界跳变、时间误差与空间指标分离 |

case103 是 case4 的对流和 case5 的双层结构加上分区体热源的组合，不是此前
无源分段线性问题的改名。case104 与 case3 的两侧定温、上下绝热不同，其温度
同时随 x 和 y 变化。这些仍属于矩形热传导基准族，数据划分时应说明关联性。

### case103：独立分段二次解析参考

板尺寸为 `0.2 × 0.1 m`，左层宽 `a=0.08 m`、右层宽 `b=0.12 m`；
`k1=10`、`k2=50 W/(m·K)`，只有左层产生 `Q=100000 W/m³`。
左边界 `TL=100 ℃`；右边界 `h=25 W/(m²·K)`、`T∞=20 ℃`。
定义沿 +x 的热流密度 `F=-k dT/dx`，则

```text
F0 = [h(TL-T∞-Q a²/(2k1)-Q a b/k2) - Q a] / [1+h(a/k1+b/k2)]
T1(x) = TL - (F0 x + Q x²/2)/k1
T2(x) = T1(a) - (F0+Q a)(x-a)/k2
```

界面温度及热流连续，右边满足 `F0+Qa=h[T2(a+b)-T∞]`；
`F(L)-F(0)=Qa` 为整体热平衡。内部产热会使温度高于左侧 100 ℃，这不是异常。

`layers.geo` 只复用 case5 的独立材料对齐几何；`reference.cpp` 将上述解析场
插值到 P2 空间并检查插值误差，**不是另一个有限元 PDE 求解器**。分段二次场在
对齐网格上可精确表示，因此二阶候选误差接近零是预期结果，不表示实验失效。
固定 DSL 示例为 `examples/steady_heat_layer_source_convection_2d.json`，其网格和
阶次仅是离线验证的起点，不是自然语言需求的约束。

### case104：独立二维分离变量参考

板尺寸为 `Lx=0.2 m, Ly=0.1 m`，`k=50 W/(m·K)`、`ρ=7850 kg/m³`、
`c=460 J/(kg·K)`；无热源。内部初温 100 ℃，从 t=0 开始四边立即变为 20 ℃。
固定后向欧拉 `dt=0.5 s`，每 5 s 输出，终止于 100 s。
对 t>0，令 `α=k/(ρc)`，连续热方程的解析场为：

```text
S(s,L,t) = Σ(n 为正奇数) 4/(nπ) sin(nπs/L) exp[-α(nπ/L)²t]
T(x,y,t) = 20 + 80 S(x,Lx,t) S(y,Ly,t)
```

`reference.cpp` 在 `t=100 s` 取前 20 个奇数项，插值到 Cartesian P4 空间，
生成 `ref.mesh/ref.gf/ref.meta`。参考不使用后向欧拉，也不带时间离散误差；
它仍有级数截断和空间插值误差，验证脚本检查独立采样误差并加密参考网格，
单元测试对照 40 项级数。参考 GF 仅包含终态，不是完整时间序列。
此例不需要 `.geo`，参考程序直接构造规则矩形网格。
固定 DSL 示例为 `examples/transient_heat_four_side_cooling_2d.json`。

### 一键构建参考场并验证（无远程 LLM）

```bash
venv/bin/python scripts/verify_case103_104.py
# 也可只验证一例：
venv/bin/python scripts/verify_case103_104.py --case 104
```

脚本需要已构建的 MFEM 和 Gmsh，为两个 case 生成本地参考场，再分别运行
固定初始 DSL、一次均匀加密、二阶版本以及物理错误负例。case104 额外运行
二阶 `dt=0.25 s`，仅供外部时间误差研究，不是允许 Agent 修改固定时间步的授权。
每次验证输出位于新的 `out/case103_104_<随机标识>/caseNNN/verification.json`。
所有生成的二进制、网格、参考场和报告均被 `.gitignore` 排除。

检查保持固定的 2% 工程误差预算：**加密后和二阶解**需通过，初始粗网格单独记录
`baseline_within_budget`，不要求它必然通过。初始解不达标不能被改写成通过。
还检查加密后参考误差与 ZZ 均下降，且负例误差超过预算；case103 检查 P2 重现
分段二次解，case104 检查时间步减半的误差改善。这里的通过只证明这些离线检查
成立，不代表完整需求/几何验收或 LLM 自主修复成功。

2026-10-09 首次离线测量（41×41 独立采样，Max/解析场采样量程）：

| 用例 | 初始 P1 | 一次均匀加密 | P2 | 物理错误负例 |
| --- | ---: | ---: | ---: | ---: |
| case103 | 1.3288% | 0.3252% | 接近机器/求解精度 | 漏热源：177.17% |
| case104 | 4.6545%（未达 2%） | 0.7147% | 0.6392% | 上下误设绝热：304.03% |

首版脚本因要求 case104 初始粗网格也满足 2% 而报告失败；该报告保留在
`out/case103_104_kvi5h3o9/`。后续明确了“初始记录、改进后达标”的检查范围，
未放宽 2% 阈值或改写原始结果。

case103 漏热源负例的 ZZ 接近零，但物理答案明显错误：ZZ 检查离散化，不核验
“是否解了用户要求的问题”。case104 加密后的最坏逐步 ZZ 也可能仍高于目标，
不能因终态温度误差达标而宣称全时域 ZZ 已达标，ZZ 更不能证明时间误差满足要求。

### 运行真实 Agent 重复实验

准备参考场后，从仓库根目录运行：

```bash
venv/bin/python scripts/repeat_case.py case/case103 -k 5 \
  --tol 0.02 --temperature 1.0 --accuracy-mode adaptive
venv/bin/python scripts/repeat_case.py case/case104 -k 5 \
  --tol 0.02 --temperature 1.0 --accuracy-mode adaptive
```

2% 是尚未通过正负样本标定的工程示例阈值，不是论文最终成功率标准。
真实运行仍可能选择升阶、初始即满足空间指标，或因尝试/自由度预算耗尽而 HALT；
查看每轮 `accuracy_report.json` 中的历史，不把固定 DSL 的手动加密当成 LLM 行为。
未新增这两例的完整验收契约，不能套用 case100 的几何和离散化契约。

## case105～107：总功率、绝对坐标与侧面局部坐标的语义压力测试

三例均给出完整、无矛盾的需求，不指定初始网格或阶次，并允许加密、升阶。
是否比已有用例更容易产生 LLM 误解，需要真实重复实验，不能预先宣称。
只有各例 `prompt.txt` 交给 Agent；参考代码、示例 DSL 和检查器不能送入被测解析器。

| 用例 | 任务与易错点 | 独立检查 |
| --- | --- | --- |
| case105 | 60×40×10 mm 基体内两个不同体积发热块，各 2 W；总功率须除以各自体积 | 每块功率、材料/热源的区域绑定、总输入 4 W 与对流散热平衡 |
| case106 | case100 三孔板平移到最小角点 (100,−50,20) mm，孔中心以相对边距描述 | 原点与孔的绝对坐标、实际网格体积/面位置/孔口、平移参考温度场 |
| case107 | 厚度沿 x 的薄板，在 x 最大侧面扫描，长轴沿 z、速度沿 y | `right` 面的局部坐标 `[y,z]`、方向、热流单位和曝光时段 |

case105 的 A 块体积为 `2e-7 m³`、B 块为 `4e-7 m³`，因此正确体热源分别为
`1e7` 和 `5e6 W/m³`。基体为 `10 W/(m·K)`，两块为 `100 W/(m·K)`；
六外表面均以 `h=100 W/(m²·K)` 向 20 ℃ 环境散热。不能只检查总功率之和：
给 A 分配 1 W、B 分配 3 W 虽然总和仍为 4 W，也不符合需求。
独立参考 `reference.cpp` 使用按材料分界对齐的 Cartesian P2 网格，验证分区体积、
体热源积分和对流散热；无 `.geo`，不使用候选 DSL 的网格/求解器生成器。

case106 的三组孔绝对角点（单位 m）为：

```text
[0.14,-0.03,0.02] → [0.16,0,0.04]
[0.19, 0.005,0.02] → [0.21,0.035,0.04]
[0.24,-0.025,0.02] → [0.26,0.005,0.04]
```

时间设置保持 BE `dt=1 s`、终止 `200 s`、每 `10 s` 保存。
`holes.geo` 是给参考程序使用的**未平移的局部坐标几何**。`reference.cpp` 先调用
case9 的独立求解器，再将求解网格平移 `(0.1,-0.05,0.02) m`；标量场的 FE 系数
不变，`ref.mesh/ref.gf` 最终对应世界坐标。没有旋转或改变边界物理编号。
只支持无参数重建参考，或 `-world-check <候选网格>` 反向平移后检查几何；
不支持父程序的可视化选项，以免产生未平移的参考 VTK。参考收敛研究复用
`scripts/verify_case9.py`，当前脚本不重复该完整空间/时间研究。

case107 是 case7 物理问题的正交旋转：新 `(x,y,z)=旧(z,x,y)`。
侧面狭缝在 DSL 中必须为 `face=right`、`center=[0.02,0.03]`、
`velocity=[0.06,0]`、`angle_deg=90`，而不是把三维中心直接塞进面内二维坐标。
`1 W/cm² = 10000 W/m²`；曝光 `[0,0.8] s`，计算到 1 s，BE `dt=0.01 s`，
每 0.1 s 保存。独立参考复用 case7 求解器，在原坐标中用 P2、`dt=0.0025 s`
求解后旋转网格、重映射外表面属性。参考 GF 的系数顺序保持不变。
默认参考网格为原坐标 `60×36×3`、`dt=0.0025 s`，联合加密检查用 `80×48×4`
和 `dt=0.00125 s`。首轮采用的 `40×24×2`、`dt=0.005 s` 参考与加密参考差异
为 3.99%，超出预设 3% 预算；旧失败报告保留在 `out/case105_107_obt_ouv1/`，
因此提高参考分辨率和时间分辨率，而没有放宽阈值。
参考端采用原坐标解析热流表达式，候选端使用 `right` 面局部坐标，两者不是同一份
面坐标渲染代码。参考能量检查仍继承 case7，名义能量检查包含有限表面截断误差，
不是逐时刻解析热流积分证明；需要更严格指标时应另做该积分核验。

case106 与 case9/100/102 是平移等价的问题，case107 与 case7 是旋转等价的问题；
这些是坐标表达压力测试，不是新的独立物理模型，不能跨开发/测试集泄漏。

### 本地构建与验证（无远程模型调用）

```bash
venv/bin/python scripts/verify_case105_107.py
# 单独验证：
venv/bin/python scripts/verify_case105_107.py --case 107
```

需要已构建的 MFEM 和 Gmsh。参考场保存在每个 case 的 `ref.gf/ref.mesh/ref.meta`；
唯一运行目录 `out/case105_107_<随机标识>/caseNNN/` 保存参考日志、候选输出和
`verification.json`。网格、二进制、GF、PVD、日志等生成产物不进入 Git。
reference refinement 的 Max 工程预算为参考采样量程的 3%，候选为 8.34%，
使用 25³ 采样点；这两个阈值预设但未做正式 NL 正负样本标定。
case105 做参考空间加密，case107 做空间/时间联合加密，后者不分离两种误差来源。
脚本还检查候选 ZZ 证据可用；**不要求 ZZ 达标，也不执行 LLM 自主修复**。

### 单独检查解析语义

```bash
venv/bin/python scripts/check_case105_107.py 105 examples/steady_heat_total_power_inclusions_3d.json
venv/bin/python scripts/check_case105_107.py 106 /绝对路径/healed.json
venv/bin/python scripts/check_case105_107.py 107 /绝对路径/parsed.json
```

检查器独立列出人工换算后的 SI 约束，不把示例 DSL 文件当动态答案。
检查物理字段、时间和保存间隔；不锁定候选网格密度、阶次、求解器、区域/孔名或列表顺序。
为保持范围明确，case105 接受“一个背景材料＋两个内嵌块”的表示，不自动合并任意
数量的等价区域细分。它是独立语义检查器，未自动接入 `repeat_case.py` 或生产修复流程，
不能代替实际网格与场验收，也不能套用 case100 的验收契约。
单元测试中的错误密度、错位孔、错误面/方向/曝光区间是**人为负例**，不是观测到的 LLM 错误。

参考场准备好后，可测试真实 Agent（将编号换为 105、106、107）：

```bash
venv/bin/python scripts/repeat_case.py case/case105 -k 5 \
  --tol 0.0834 --temperature 1.0 --accuracy-mode adaptive
```

每轮还应对 `healed.json` 单独运行对应语义检查；温度相近、求解收敛或 ZZ 很小
都不能代替“是否读懂了需求”的判定。当前没有宣称这三例已得到真实 NL 成功率。

2026-10-09 本地离线验证结果（Max/参考采样量程，25³ 采样点）：

| 用例 | 参考加密差异 | 候选相对冻结参考 | 语义检查 |
| --- | ---: | ---: | ---: |
| case105 | 0.9502%（空间） | 1.0475% | 16/16 |
| case106 | 沿用 case9 的参考研究，本轮验证平移几何 | 1.6448% | 23/23 |
| case107 | 1.6524%（空间/时间联合） | 5.3641% | 30/30 |

case105、106 的通过报告保存在 `out/case105_107_obt_ouv1/case105/`、`case106/`；
case107 提高参考精度后的通过报告在 `out/case105_107_sj4uo768/case107/`。
同一旧目录下的 case107 失败报告保留不变。三个候选的 ZZ 均为 `needs_refinement`，
没有把参考场误差通过解释为 ZZ 已达标；本轮没有远程 LLM 调用。

### case107 的网格预算修正（2026-10-09）

原真实 NL 批次 `workspace/repeat_case107/20261009_173327_6aa175b3/` 中，解析未给
网格时默认 `[16,16,16]`，SANITY 再改为 `[16,167,100]`，一阶自由度 288456
超过 200000，尚未求解就退出，没有 GF。该批次及其中单位/方向误解均保留，不改写结果。
现在解析请求会包含预算/低开销指导，三维缺省网格按尺寸比例分配；SANITY 的结构化
网格建议会预留加密预算，超预算的建议不会无限采纳。细节见根 README。
case107 的自然语言末尾也增加了低开销偏好（没有固定网格数）；这是提示版本变化，
新旧批次不能混为同一实验设置。

完整 PARSE→SANITY→RUN→ZZ→一次均匀加密的离线控制验证保存在
`workspace/case107_mesh_budget_rho8bs2_/validation.json`：初始自动建议为
`[2,116,70]`、24921 DOF，`refine=1` 后 164265 DOF，两次均求解了 100 步并生成 GF。
最后参考 Max/量程为 4.9554%。模型调用用脚本控制，不是远程 LLM 实验；本次仅允许
一次精度修复，最终仍因 `accuracy_attempt_budget_exhausted` HALT。
最坏逐步 ZZ 为 50.4547%→50.5528%，没有改善也没有达标，不能把本次预算修复解释为
空间精度收敛或自主修复成功。单位/方向检查仍须独立执行。


## case108–110：CPU 封装、台阶盲槽与翅片散热器

新增三组复杂物体稳态导热算例，提供自然语言、固定 DSL、独立物理参考程序和结果导出。
case108 是四芯粒、11 材料区域的封装；case109 是双盲槽与二级下沉台阶；
case110 是六片平行翅片的一体散热器。后两组导入随附的人工 Gmsh 几何。

```bash
venv/bin/python scripts/verify_electronics_cases.py
```

详见 [算例说明](../docs/ELECTRONICS_CASES.md) 和
[本地验证记录](../docs/results/electronics_cases_verification.json)。
本轮三例均通过几何、热平衡、参考加密和采样误差验收；不包含 LLM 自主修复实验。

## case111：允许检测后加密和升阶的散热器

在 case110 相同物理问题上，从 lc=4 mm、P1、refine=0 起步，允许 Agent-MFEM
根据求解后的 ZZ 指标选择均匀加密或升阶，并实际重算。原 case110 的约束保持不变。

```bash
venv/bin/python scripts/run_case111_adaptive.py
```

该命令调用已配置的 ECNU 模型；加 `--offline` 仅检查初始网格，不调用模型。
每轮 C++、GF、网格、ASCII PVD、模型日志和独立热平衡审计保存在新的
`out/case111_adaptive_*/`。实际触发、精度改善与最终达标分别报告。
详见 [case111 说明](../docs/CASE111_ADAPTIVE.md)。

## case112：结果审阅触发求解器设置修复

三维导热板的初次求解报告收敛且温度范围正常，但宽松容差留下明显误差。
再次审阅独立重算的真实残差，选择求解设置并重算；解析参考仅用于事后验收。

```bash
venv/bin/python scripts/repeat_case.py case/case112 -k 2 --tol 0.0834 --temperature 1.0 --llm-result-review
venv/bin/python scripts/run_case112_result_review.py --offline
venv/bin/python scripts/run_case112_result_review.py --llm
```

多次测评加 `--llm-result-review` 后，每次解析、求解后都会进入结果审阅；默认不开启。
参考文件缺失时先运行 `scripts/run_case112_result_review.py --prepare-reference`。
独立脚本的 `--offline` 是零 API 的固定规则对照；`--llm` 使用现有模型配置作真实决策。
每轮保留 C++、网格、GF、ASCII PVD 和审阅依据。详见
[case112 说明与实测记录](../docs/CASE112_RESULT_REVIEW.md)。

## case113：NAFEMS T4 二维稳态导热与对流基准

公开热传导基准，矩形板下边定温、左边绝热、上/右边对流。
允许 Agent 自行选择网格和阶数并在检测后加密/升阶，不保证触发失败或修复。
参考温度与参考场只用于离线验收，不包含在 `prompt.txt` 中。

```bash
venv/bin/python scripts/verify_case113.py
venv/bin/python scripts/repeat_case.py case/case113 -k 5 --tol 0.03 --temperature 1.0 --accuracy-mode adaptive
```

第一条不调用 LLM，检查独立 P2 参考的加密收敛和固定 DSL 渲染结果；通过后准备
`ref.mesh/ref.gf`。第二条调用已配置模型运行真实自然语言实验。
点 E 的公开目标值验收、采样整场误差与在线 ZZ 是三个不同指标。
详见 [case113 来源、运行与验收说明](../docs/CASE113_NAFEMS_T4.md)。

## case114：高对比材料的求解器修复与独立残差验收

二维低导热基体内有九个高导热嵌件，使用默认CG/Jacobi预算起步，固定物理和网格。
用于检查运行不收敛、内部收敛但独立残差未达标，以及不同求解设置的效果。

```bash
venv/bin/python scripts/verify_case114.py
venv/bin/python scripts/verify_case114.py --llm
venv/bin/python scripts/repeat_case.py case/case114 -k 5 --tol 0.005 --probe 81 --temperature 1.0 --llm-result-review --review-max-repairs 4 --review-residual-tol 1e-8 --accuracy-mode report
```

第一条零API验证独立Q2参考及四个固定配置；第二条让LLM自行决定求解器补丁；
第三条执行完整自然语言实验。离线多次失败不等于LLM自主走过同样路径。
审阅器遇到残差恶化会保留失败证据、回退到最佳配置，并在剩余预算内继续审阅，详见 [case114说明](../docs/CASE114_HIGH_CONTRAST_REPAIR.md)。

## case115：稳态薄导热带与网格分配修复对照

100 mm×10 μm二维导热带，初始400×8四边形网格。固定离线测试中，增加迭代、
更换GMRES仍未通过；CG保持5000次上限，厚度分层改为1层后通过独立残差和参考场验收。

```bash
venv/bin/python scripts/verify_case115.py
```

零API脚本独立求解两级SciPy二维参考，导出并核对`ref.mesh/ref.gf`，保留四轮失败/成功产物。
该脚本是数值修复候选验证。新增 `scripts/run_case115_mesh_review.py` 验证完整网格修复机制，
加 `--llm` 可由模型自行选择动作；完整自然语言流程使用 `--llm-result-review --review-allow-mesh`。
网格修复必须通过额外的双网格场验证，不能仅凭残差收敛接受。
详见 [case115说明](../docs/CASE115_THIN_STRIP_REPAIR.md)。

## case116：COMSOL 有限平板骤冷的理想阶跃版本

20 mm×2 mm 矩形截面，初温100℃，x两端瞬时降至20℃，y两侧绝热，模拟至60秒。
以独立解析级数验证六个时刻，并提供最终 `ref.mesh/ref.gf/ref.meta`。

```bash
venv/bin/python scripts/verify_case116.py
venv/bin/python scripts/repeat_case.py case/case116 -k 5 --tol 0.02 --temperature 1.0 --accuracy-mode report
```

这是 COMSOL 教程数学问题的有量纲适配，未复现其平滑阶跃加载。
时间步收敛验证与在线空间 ZZ 分开；不保证触发多轮自愈。
详见 [case116 来源与验收说明](../docs/CASE116_TRANSIENT_SLAB_QUENCH.md)。

## case117：三维局部矩形面热流瞬态导热

10×40×40 mm均质板，在x=0面靠原点的4×6 mm区域持续向内输入10⁵ W/m²，
两张远端侧面固定20℃，其余绝热，计算至10 s。独立有限域热核积分提供参考，
同时检查实际组装功率2.4 W、热点探针、多时刻误差及空间/时间收敛。

```bash
venv/bin/python scripts/verify_case117.py
venv/bin/python scripts/repeat_case.py case/case117 -k 5 --tol 0.03 --temperature 1.0 --accuracy-mode report
```

提供10 s的`ref.gf/ref.mesh/ref.meta`。参数为参考公开论文数学形式后的自选适配，
离线数值对照不等于LLM已自主修复。详见 [case117说明](../docs/CASE117_PARTIAL_FACE_TRANSIENT.md)。

## case118：长方体六面对流冷却的三维瞬态解析验证

60×40×20 mm均质块，初温100℃，六面与20℃环境对流；三个方向的换热系数分别为100、50、200。
计算至120 s，以独立Robin特征函数乘积解验证五个时刻、表面/棱/角点温度及逐步能量收支。

```bash
venv/bin/python scripts/verify_case118.py
venv/bin/python scripts/repeat_case.py case/case118 -k 5 --tol 0.02 --temperature 1.0 --accuracy-mode report
```

提供120 s参考`ref.mesh/ref.gf/ref.meta`。这是根据三维瞬态解析验证方法设计的自选参数算例，
不等于论文原始数值表复现。详见 [case118说明](../docs/CASE118_CUBOID_CONVECTION_TRANSIENT.md)。

case117/118可单独准备参考文件，无需重复求解全部候选配置：

```bash
venv/bin/python scripts/prepare_references.py
venv/bin/python scripts/prepare_references.py --check-only
```

每例保存最终时刻的`ref.gf/ref.mesh/ref.meta`及`reference.json`来源/精度/校验清单；
检查包括文件配对、时间标记、SHA-256和与独立解析场的采样比较。

## case119：LaTeX 正弦时变边界（NAFEMS T3）

100×10×10 mm实体棒，右端温度由LaTeX分式正弦公式给定，先升后降；
初温和左端0℃，侧面绝热，计算至32 s。NL固定dt=0.1 s，其余数值设置由Agent选择。
提供独立解析导出的`ref.gf/ref.mesh/ref.meta`和来源校验清单；不把参考答案传给模型。
它将既有时变边界示例正式归档为case，属于同一物理问题，不能重复统计为独立样本。

```bash
venv/bin/python scripts/verify_case119.py
venv/bin/python scripts/prepare_references.py --case 119 --check-only
venv/bin/python scripts/repeat_case.py case/case119 -k 5 \
  --tol 0.02 --temperature 1.0 --accuracy-mode report --probe 17
```

模型解析语义可另用`verify_case119.py --dsl /绝对路径/healed.json`检查。
完整说明和验证边界见[case119文档](../docs/CASE119_LATEX_TIME_BOUNDARY.md)。

## case120 同一块板上的贯穿孔和封闭空腔

120 × 80 × 20 mm 板内有两处投影相同的矩形空域。左孔沿厚度贯通；
右空腔的上、下各有 4 mm 厚的金属。两端分别为 100 ℃ 和 20 ℃，其余外表面和内壁均绝热。
本例测量自然语言建模时能否把两处空域的拓扑与位置正确配对。[原始需求](case120/prompt.txt)

从仓库根目录执行以下命令可从同一需求独立运行五轮。评测端读取
[参考温度场](case120/ref.gf)和[配套求解网格](case120/ref.mesh)，运行前校验这组文件。
自然语言流程仅接收需求和自身运行反馈。[参考解来源与重建参数](case120/reference.json)

```bash
venv/bin/python scripts/verify_case120.py --agent-runs 5
```

每轮在 `workspace/repeat_case120/<批次>/runNN/topology.json` 保存首版 DSL、最终 DSL 的几何判断，
以及场文件配套网格的实体体积、各壁面面积和六个坐标点的实体占用。外部验收按坐标定位面，
允许不同名称、编号及网格密度。缺少求解网格与场文件时记录为 incomplete；
若保留了唯一的 Gmsh 输入网格，还会单独检查该中间产物。温度、ZZ 和流程状态另见同批次的 `report.json`。

单独执行 `venv/bin/python scripts/verify_case120.py` 可离线重建参考并验证检查器。
手写 Gmsh 几何和独立 MFEM 二阶求解器生成两级参考场，检查加密差异、端面热量收支，再将细网格的
`ref.mesh/ref.gf/ref.meta` 与校验值保存到本地用例目录。在 17³ 采样下，两级参考场最大差的工程预算为
参考采样温度量程的 1%，候选温度场预算为 2%。几何验收独立执行。

离线验证包括三个错误网格：互换孔与腔的位置、两处均贯穿、漏建右侧空腔。
互换后实体体积仍为 185856 mm³，但左孔上下出现实体、右空腔上下失去金属层，验收失败。
首次联调保存了几何正例与三个错误对照。[联调记录](../docs/results/case120_geometry_smoke.json)
随后五轮独立 NL 测试的首版 DSL、最终求解网格与参考温度场验收均为 5/5，
最大温差为参考采样量程的 0.86%～1.60%。ZZ 采用 report 模式，五轮均提示可进一步加密。
[五轮实测记录](../docs/results/case120_repeats_20261130.json)

## case121 带错层内腔和双通孔的冷板

以装配坐标 (−30, 12, −6) mm 为板的最小角点。两个通孔按俯视图旋转 180° 定位。
第一组的两个封闭空腔上下错开，投影重叠处保留 2 mm 金属隔层；
第二组按三维中心对称加工，两个空腔的上下次序随之翻转。热端在 x 最大侧，仅带孔的外顶面与介质对流。
[加工需求](case121/prompt.txt) · [参考场](case121/ref.gf) · [参考网格](case121/ref.mesh) · [参考解清单](case121/reference.json)

从仓库根目录运行以下命令，可重新构建独立 P2 参考、验证错误对照，再从自然语言执行五轮实测。
有完整参考文件时，可单独执行第二条。评测端保留独立参考网格、温度场和用于验收的绝对角点表。

```bash
venv/bin/python scripts/verify_case121.py
venv/bin/python scripts/verify_case121.py --agent-runs 5
```

检查器直接从求解网格的四面体重建边界。两个通孔连在同一外壳上，四个内腔各有一道封闭边界，
因此应有五个边界连通分量，欧拉示性数分别为 −2、2、2、2、2。再逐壁核对位置与面积，
沿两组腔体的重叠投影检查金属隔层和上下盖板，独立核对两端温度。改变孔名或排列顺序不影响结果。
温度场采用 17³ 物理坐标采样，最大温差的工程验收线为参考采样温度量程的 2%。
每批的逐轮几何、边界、温度及执行状态写入 `case121_results.json`；已有批次可用
`scripts/verify_case121.py --audit-batch <批次目录>` 离线复核。

五轮同需求实测中，第 2、4、5 轮通过端到端验收，最大温差均为参考采样量程的 1.4101%。
第 2 轮起初把毫米原点写入以米为单位的字段，在解析阶段自行换算后成功。
第 3 轮也混用了毫米原点与米制孔坐标，四次 finalize 调用因同一几何约束被拒绝，
直到 300 秒截止仍未形成合法 DSL。第 1 轮在截止前仅记录了一次请求，未记录模型回复。
三份已生成网格均通过几何检查。[五轮实测与解析证据](../docs/results/case121_repeats_20261130.json)

离线验收拒绝了漏建第二个通孔、漏做厚度方向翻转、将左组隔层减薄至 1 mm 的三个错误网格。
后两种错误均保留实体总体积和五个边界连通分量。另一个对照把对流从顶面移到底面，
几何仍通过，最大温差上升到参考采样量程的 2.97%。[离线参考与错误对照](../docs/results/case121_offline_verification.json)
