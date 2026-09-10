编译：
cd /Users/ych/Desktop/GraduationProject/agent-mfem/case/case8 && M=$(cd ../.. && venv/bin/python -c "from agent_mfem.runner import mfem_dir; print(mfem_dir())") && c++ -std=c++11 -O3 -DNDEBUG -I $M/build -I $M reference.cpp $M/build/libmfem.a -o reference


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
