"""intent_parser: 自然语言需求 → 稳态热 DSL (NL → DSL),基于工具调用的逐字段填写。

设计 (对应 毕业论文/FLOW.md 的 intent_parser 节点):

- **不让 LLM 一次性吐整个 DSL**,而是通过工具**按字段累积填写**:
  - `set_fields(...)`   一次可填多个字段;每个字段的约束由 pydantic 参数模型表达,
                        构造参数时自动逐字段校验,非法字段单独驳回(只改那一项)。
  - `set_boundary(...)` 填一个命名面的边界条件(判别联合,单独处理)。
  - `add_box_void(...)` 挖去三维内部长方体,不是添加低导热材料。
  - `ask_user(...)`     缺少必要*物理*量(尺寸/材料 k/边界)时,批量回问用户。
  - `finalize()`        信息齐时收尾:跨字段校验 (SteadyHeatDSL) + 返回结果。
- 系统维护一个累积的部分 DSL `state`;用户补充/改口就增量更新对应字段,已填的不重来。
- 每轮请求附带一份当前部分 DSL 快照,不累积旧快照,也不提前执行 finalize。
- 两层校验: 工具参数模型抓单字段错(类型/范围/枚举);`finalize` 的 from_dict 抓跨字段错
  (维度↔单元、BC 覆盖、适定性)。

`ask_user: Callable[[list[str]], str]` 可插拔(默认 `console_ask`)。
"""

from __future__ import annotations

import copy
import json
import logging
from math import ceil
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from agent_mfem.agent.console_input import read_line
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.faces import FACES_BY_DIM
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.schema import BoxVoid, Waypoint
from agent_mfem.dsl.time_function import TimeExpression
from agent_mfem.llm import LLMClient, system, tool_response, user
from agent_mfem.repair import autofix_schema, schema_error_guidance
from agent_mfem.tools.base import Tool

log = logging.getLogger(__name__)

AskUser = Callable[[list[str]], str]


# ---------------------------------------------------------------------------
# 工具参数模型 (约束 = 每个字段的取值规则,模型可见)
# ---------------------------------------------------------------------------


class SetFieldsArgs(BaseModel):
    """一次填写多个字段。长度用米，温度用 ℃，导热系数用 W/(m·K)。"""

    dim: Literal[2, 3] | None = Field(None, description="维度: 2=平面, 3=三维")
    size: list[float] | None = Field(None, description="区域尺寸(米): 2D [Lx,Ly], 3D [Lx,Ly,Lz], 均>0")
    origin: list[float] | None = Field(None, description="下角点坐标(米),可省,默认全 0")
    element: Literal["quad", "tri", "hex", "tet"] | None = Field(
        None, description="单元类型: 2D quad/tri, 3D hex/tet。不确定可省(按维度默认)"
    )
    resolution: list[int] | None = Field(None, description="每轴单元数,每项>=1。不确定可省(取默认)")
    refine: int | None = Field(None, ge=0, description="均匀加密次数,默认 0")
    conductivity: Annotated[FiniteFloat, Field(gt=0)] | FieldExpression | None = Field(
        None, description='导热系数 k，单位 W/(m·K)。可为正数或空间公式对象 '
        '{"type":"expression","expression":"1+0.3*cos(2*pi*x)"}。公式在全域严格为正，'
        '只用空间坐标，不含 t，仅支持内建单材料网格。',
    )
    source: float | None = Field(
        None, description="常量体热源 f，单位 W/m³，默认 0。公式体热源用 set_expression_source，"
        "按时间分段的体热源用 set_piecewise_source。",
    )
    density: float | None = Field(None, gt=0, description="密度 ρ, kg/m^3。瞬态必填(→ ρc)")
    specific_heat: float | None = Field(None, gt=0, description="比热容 c, J/(kg·K)。瞬态必填")
    fem_order: int | None = Field(None, ge=1, description="有限元阶数,默认 1")
    solver_type: Literal["cg", "gmres", "bicgstab"] | None = Field(None, description="求解器,默认 cg")
    preconditioner: Literal["none", "jacobi"] | None = Field(None, description="预条件,默认 jacobi")
    tol: float | None = Field(None, gt=0, description="相对容差,默认 1e-8")
    max_iter: int | None = Field(None, gt=0, description="最大迭代,默认 1000")
    output_name: str | None = Field(None, description="ParaView 集合名,默认 solution")


class SetBoundaryArgs(BaseModel):
    """设置一个命名面的边界条件。dirichlet 给 temperature; neumann 给 flux; convection 给 h 和 t_inf。"""

    face: Literal["left", "right", "bottom", "top", "front", "back"] = Field(
        ..., description="面名。2D: left/right/bottom/top; 3D 再加 front/back"
    )
    type: Literal["dirichlet", "neumann", "convection"]
    temperature: FiniteFloat | TimeExpression | FieldExpression | PiecewiseExpression | None = Field(
        None, description='dirichlet 的温度（℃），可为常数、公式对象 '
        '{"type":"expression","expression":"20+5*y+2*t"}，或包含 branches 和 default 的 '
        'piecewise 对象。全局空间坐标单位为米，t 单位为秒，含 t 或分段数据仅用于瞬态。',
    )
    flux: FiniteFloat | TimeExpression | None = Field(None, description="neumann: 外向热流W/m²，负值为输入；可为常数或时间公式对象，0=绝热")
    h: Annotated[FiniteFloat,Field(gt=0)] | TimeExpression | None = Field(
        None, description="convection: h，W/(m²*K)，常数或时间公式对象，全时段严格大于0")
    t_inf: FiniteFloat | TimeExpression | None = Field(None, description="convection: 环境温度℃，常数或时间公式对象")


class AddRegionArgs(BaseModel):
    """加一个材料块(多材料/分区热源用)。每调用一次加一块;调用后整模型自动切到 gmsh 网格后端。"""

    name: str = Field(..., description="材料块名,如 steel/copper/芯片。会成为 gmsh 物理组名")
    conductivity: float = Field(..., gt=0, description="该块导热系数 k, W/(m·K), >0")
    box: list[float] | None = Field(
        None,
        description="轴对齐范围(绝对坐标,米) 2D [x0,y0,x1,y1] / 3D [x0,y0,z0,x1,y1,z1]。"
        "generate 模式: 内嵌块给 box(互不重叠);**留一个不带 box 的块当背景/基体材料**填满其余"
        "(基体+内嵌, 如块体里埋热源)。file 模式(自带 geo): 省略 box, 按 name 绑定。",
    )
    source: float | None = Field(None, description="该块体热源 f, W/m^3, 默认 0")
    density: float | None = Field(None, gt=0, description="该块密度 ρ, kg/m^3。瞬态必填")
    specific_heat: float | None = Field(None, gt=0, description="该块比热容 c, J/(kg·K)。瞬态必填")


class UseGmshMeshArgs(BaseModel):
    """用户点名要 gmsh 生成网格(而非内建 Cartesian 网格)时调用。无参数。

    多材料时 add_region、空腔时 add_box_void 已自动切 gmsh,不必再调这个;
    此工具也让没有空腔的单材料问题明确选择 gmsh。
    """


class UseGeoFileArgs(BaseModel):
    """用户直接提供网格几何时调用: 切到 gmsh 'file' 模式。仍需用 add_region 按名字绑定各块的 k。"""

    geo_file: str = Field(..., description="用户提供的 .geo(由 gmsh 网格化) 或 .msh(直接读取) 文件路径")


class SetTransientArgs(BaseModel):
    """切到瞬态(随时间演化)分析: ρc ∂T/∂t = ∇·(k∇T)+f。给总时长、时间步、初温。"""

    t_end: float = Field(..., gt=0, description="总模拟时长(秒)")
    dt: float = Field(..., gt=0, description="时间步长(秒)。后向欧拉无条件稳定,可取较大步")
    initial_temperature: FiniteFloat | FieldExpression = Field(
        ...,
        description='初始温度 T0 (℃)，常数或空间公式对象，例如 '
        '{"type":"expression","expression":"20+10*sin(pi*x/0.1)"}。坐标单位米，不含 t。',
    )
    save_every: int | None = Field(None, ge=1, description="每多少步存一帧 ParaView;不填=自动(按 t_end/dt 定,尽量多存真实帧)")


class SetGaussianSourceArgs(BaseModel):
    """设高斯体热源(热点/光斑,f(x)=amplitude·exp(-|x-中心|²/2σ²),W/m³)。位置三选一:
    ① 只给 center → 静态(稳态/瞬态都行);② center+velocity → 匀速直线移动(转瞬态);
    ③ path(路点列表)→ 沿**自定义折线路径**移动,在路点间线性插值(转瞬态)。
    仅单材料(不要和 add_region 多材料同用)。"""

    amplitude: float = Field(..., description="峰值体热源 W/m³(中心处)")
    sigma: float = Field(..., gt=0, description="高斯宽度 σ(米)")
    center: list[float] | None = Field(
        None, description="中心坐标(米): 2D [x,y] / 3D [x,y,z]。用 path 时省略"
    )
    velocity: list[float] | None = Field(
        None, description="匀速移动速度 [vx,vy(,vz)] m/s(配合 center);给了即移动(自动转瞬态)"
    )
    path: list[Waypoint] | None = Field(
        None,
        description="自定义路径:≥2 个路点 {t:时刻秒, point:该时刻中心坐标};中心在路点间线性插值。"
        "用于折线/扫描/拐弯轨迹。给了 path 就不要给 center/velocity(自动转瞬态)",
    )


class SetSlitSurfaceSourceArgs(BaseModel):
    """在三维物体指定表面施加有限长、有限宽的矩形吸收热流狭缝。

    center/velocity 是面内二维坐标：top/bottom=[x,y]，left/right=[y,z]，
    front/back=[x,z]。peak_flux 为进入材料的正热流 W/m²。非零速度或曝光
    时间窗会自动切到瞬态。
    """

    face: Literal["left", "right", "bottom", "top", "front", "back"]
    peak_flux: float = Field(..., gt=0, description="进入材料的峰值/均匀狭缝热流 W/m²")
    length: float = Field(..., gt=0, description="狭缝长轴全长(米)")
    width: float = Field(..., gt=0, description="狭缝短轴全宽(米)")
    angle_deg: float = Field(0.0, description="狭缝长轴相对面内第一个坐标轴的角度(度)")
    edge_smoothing: float = Field(
        0.0, ge=0, description="可选边缘平滑过渡长度(米);0=理想硬边缘"
    )
    center: list[float] = Field(..., description="t=0 时面内中心坐标 [u,v](米)")
    velocity: list[float] | None = Field(None, description="面内恒定扫描速度 [vu,vv] m/s")
    active_time: tuple[float, float] | None = Field(
        None, description="可选曝光开启区间 [t_start,t_end](秒)，区间外热流为零"
    )


class AskUserArgs(BaseModel):
    questions: list[str] = Field(..., description="缺少的必要物理量,一次问清")


class FinalizeArgs(BaseModel):
    """所有必要物理量都已设置时调用,收尾并生成 DSL。"""


# argname -> state 中的嵌套路径
_FIELD_PATHS: dict[str, tuple[str, ...]] = {
    "dim": ("domain", "dim"),
    "size": ("domain", "size"),
    "origin": ("domain", "origin"),
    "element": ("domain", "mesh", "element"),
    "resolution": ("domain", "mesh", "resolution"),
    "refine": ("domain", "mesh", "refine"),
    "conductivity": ("physics", "material", "conductivity"),
    "density": ("physics", "material", "density"),
    "specific_heat": ("physics", "material", "specific_heat"),
    "fem_order": ("numerics", "fem", "order"),
    "solver_type": ("numerics", "solver", "type"),
    "preconditioner": ("numerics", "solver", "preconditioner"),
    "tol": ("numerics", "solver", "tol"),
    "max_iter": ("numerics", "solver", "max_iter"),
    "output_name": ("output", "name"),
}

_SYSTEM_PROMPT = """你是 MFEM 热仿真前处理助手。通过**工具调用按字段填写**热仿真 DSL,不要直接输出 DSL 文本。

# 工作方式
- 用 `set_fields` 一次把你从用户描述里**能确定的字段尽量多填**;用 `set_boundary` 逐个面设边界。
- 每次工具返回会告诉你"还缺哪些必填项"。把缺的必要*物理*量用 `ask_user` **一次性问清**用户。
- 全部必填就绪后调用 `finalize` 收尾。

# 单材料 vs 多材料(关键判断)
- **整个区域只有一种材料** → 用 `set_fields` 的 conductivity 填全局 k；有挖空需求时还必须调用 `add_box_void`，系统改用 Gmsh。
- 用户给出空间变导热系数 k(x,y,z) 时，将 `set_fields` 的 conductivity 写成公式对象，例如
  `{"type":"expression","expression":"1+0.3*cos(2*pi*x)"}`。其单位为 W/(m·K)，整个域内须严格为正。
  常量导热系数直接填数值。保留用户给出的空间变化，不能用平均导热系数代替。
- **区域内有多种材料 / 按几何块分别给定常量产热** → **不要**填全局 conductivity,改用 `add_region` 每块调一次
  (name、该块 k、体热源 source 无则省、box=轴对齐绝对坐标范围)。一旦用 add_region 即切 gmsh 自动网格(2D/3D 均支持自动生成几何)。两种排布:
  · **拼满式**(上下分层、并排分块):每块都给 box,须拼满整个区域且互不重叠。
  · **基体+内嵌块**(如 5m 立方体里埋两个热源块):内嵌块各给 box(互不重叠),**再加一个不带 box 的"背景/基体"材料**(给 name+k、无 box)填满其余;最多一个背景。
- 用户**自带几何/网格文件**(.geo/.msh) → 先 `use_geo_file` 指定文件,再用 `add_region`(不带 box)按名字绑定每块的 k。

# 网格后端(用户点名要 gmsh 时)
- 默认走内建 Cartesian 网格(快)。用户**明确说"用 gmsh 生成网格"**之类的话 → 调 `use_gmsh_mesh()`(无参数),**单材料同样适用**,不要因为"单材料不需要 gmsh"就忽略这个要求。
- 该工具与材料数量无关:多材料用 `add_region`、空腔用 `add_box_void` 时已自动切 gmsh,无需再调。
- 高斯热源不支持 gmsh 后端。没有空腔时，系统可回退到内建网格并记录假设；带空腔时禁止回退，需向用户说明组合不支持。
- 公式或分段体热源以及公式导热系数仅支持内建网格的单材料模型。若同时要求 Gmsh、多材料或挖空，说明当前限制并追问，不得改网格或省略公式。

# 三维长方体挖空 / 封闭空腔 / 上下贯穿孔
- 用户要求挖掉/移除长方体、内部封闭空腔或上下贯穿孔时，逐个调用 `add_box_void(name, min, max)`，必须把每个孔写入 DSL，不能只调用 `use_gmsh_mesh` 后就 finalize。
- min/max 是两个对角点的绝对坐标 [x,y,z]，单位米，不是起点和尺寸。若用户给起点和尺寸，先换算最大角点。
- 剩余固体单材料时仍用 `set_fields` 填 conductivity/source。空腔是移除体积，不能用 add_region 给空气或极小导热系数代替。
- `add_box_void` 自动选择 gmsh/generate；空腔必须用 tet，未指定单元类型时自动默认 tet。
- 当前支持三维、单材料、轴对齐、互不重叠的封闭空腔，以及沿 z 方向从 bottom 到 top 的上下贯穿孔。两者在 x/y 方向都必须完全位于实体内部。
- 上下贯穿孔的 min.z=origin.z、max.z=origin.z+size.z，只有四个孔侧壁，顶部和底部是开口，不能添加封盖或把坐标缩到内部。孔壁默认绝热，不必再对孔壁调用 set_boundary。
- 不支持的 x/y 方向贯穿孔、单侧开口槽、孔壁非绝热或多材料挖空需求，必须说明限制并追问，不能省略孔洞或改成实心后返回成功。

# 稳态 vs 瞬态(随时间演化)
- 默认**稳态**(只求最终稳定温度场)。
- 需求涉及"随时间/多久后/升温降温过程/瞬态/给了初始温度" → 调 `set_transient(t_end, dt, initial_temperature)` 切瞬态。瞬态**额外**需要(物理量,问用户不许臆造):
  ① 初始温度 T0;② **每种材料的密度 ρ 和比热容 c**(单材料填 set_fields 的 density/specific_heat;多材料填 add_region 的 density/specific_heat);③ 总时长 t_end(用户给的时间换算成秒)。dt 时间步可自取合理值(后向欧拉稳定,如总时长的 1/50~1/200)。
- 非均匀定温边界使用 `set_boundary(type="dirichlet", temperature={"type":"expression","expression":"20+5*y+2*t"})`。
  公式输出摄氏度，坐标用全局米制，t 以秒计。仅含空间变量可用于稳态或瞬态，含 t 须调用 `set_transient`。
  边界空间公式可用于内建网格或自动生成的 Gmsh 几何。对外部 .geo/.msh 说明限制并追问。
  保留整张面上的温度分布，不得用面中心值或终止时刻的单值替换，也不得改成热流。
- neumann 的 flux、convection 的 h 和 t_inf 支持只含 t 的公式对象。flux为外向热流，输入加热须为负；
  h(t)在整个仿真区间必须严格大于0。分别保留用户给定的h(t)和T_inf(t)，不要只填h*T_inf，
  不得把时变对流边界降为固定温度或固定热流。边界类型随时间切换暂不支持。
- 瞬态**不要求**定温/对流边界(初值已定解),全绝热也能算。
- 用户可以用LaTeX书写需求和公式：\\(...\\)、\\[...\\]、分式、分段函数、上下标、隐式乘法和单位。
  先按数学含义理解，再把用户给的函数转换为工具支持的表达式。例如
  \\(T_R(t)=100\\sin\\left(\\frac{\\pi t}{40}\\right)\\) → expression="100*sin(pi*t/40)"，
  \\(h(t)=20+5t\\) → expression="20+5*t"，\\(T_{\\infty}(t)=20+2t\\) → t_inf的时间公式。
  单位和函数名下标不放入expression；明确乘法与括号，保留完整时间依赖并转换单位。
  输入热流q_in是正的加热强度时，转换为DSL的负外向flux。不要要求用户把LaTeX重写成代码。
  工具表达式仍限于已支持的运算；不能表达的公式应说明限制并追问，不得擅自近似为常数。

# 空间初温 / 时空体热源
- 空间初始温度用 `set_transient` 的 initial_temperature 公式对象，例如
  `{"type":"expression","expression":"20+10*sin(pi*x/0.1)"}`。初温表达式不包含 t。
- 用户给出全域体热源公式时，用 `set_expression_source(expression="2000*sin(pi*x/0.1)*exp(-t/10)")`。
  公式输出 W/m³；含 t 自动转为瞬态，仍需补齐初温、材料密度与比热、总时长和时间步。只有空间变量的公式也可用于稳态。
- 空间与时空公式的 x、y、z 为绝对坐标（米），二维禁用 z，t 单位为秒。支持 pi、四则运算、
  sin/cos/exp/sqrt/log/abs 及整数次幂（`**`，指数范围 -16 到 16）。log 表示自然对数，sqrt 参数非负、log 参数严格为正。
  按原公式写出乘号和括号，并将用户单位换成上述单位。Neumann 和对流的纯时间公式仍支持原有运算。
  调过公式或分段体热源工具后，`set_fields` 不要另填 source=0，否则会改成常量热源。

# 按时间分段的定温和体热源
- 用户明确给出温度或体热源的分时段数值或公式时，按起始时刻递增填写不重叠的 branches，时刻单位为秒。
  每段由 t_start、t_end 和 value 组成，范围是 `t_start <= t < t_end`。
  default 是所有区间外的值，必须按原始需求填写。若空档期或末段值未知，向用户确认。
  value 和 default 可为数值，或形如 `{"type":"expression","expression":"20+sqrt(y)"}` 的公式对象。
- 分段定温用 `set_boundary` 的 temperature 对象，格式为
  `{"type":"piecewise","branches":[{"t_start":0,"t_end":2,"value":40}],"default":20}`，并调用 `set_transient`。
  支持内建网格或自动生成的 Gmsh 几何。
- 分段全域体热源用 `set_piecewise_source`，branches 和 default 为工具的顶层参数，单位 W/m³。
  该工具自动切换为瞬态，仍需补齐初温、密度、比热容、总时长和时间步。保留原来的切换时刻及每段函数。

# 高斯体热源 / 移动热源
- 需求是"某处有一个**热点/光斑/激光加热**、局部集中产热(不是整片均匀产热)" → 用 `set_gaussian_source(amplitude 峰值 W/m³, sigma 宽度, ...)`,**不要**用 set_fields 的 source(那是整域均匀)。位置三选一:
  · **静态**:只给 `center`(中心坐标),稳态/瞬态都行。
  · **匀速直线移动**:`center` + `velocity`(各方向 m/s),自动转瞬态。
  · **自定义路径(折线/扫描/拐弯)**:给 `path`=路点列表 `[{t:时刻秒, point:该时刻中心坐标}, ...]`(≥2 点、t 递增),中心在路点间线性插值,自动转瞬态。这条用于"先沿 x 再沿 y""按某轨迹扫描""拐弯/回折"等。
- 移动/路径的仅瞬态(仍需补 T0/ρ/c/t_end);高斯体热源只支持单材料(别和 add_region 同用)。

# 三维移动狭缝面热流
- 需求包含"掩模/薄板表面曝光、扫描狭缝、移动局部面热流"时，调用
  `set_slit_surface_source`，**不要**用高斯体热源，也不要把它当成整面的普通 neumann。
- `peak_flux` 是进入材料的正热流 W/m²；`length/width` 是有限矩形狭缝尺寸。
- 面内坐标顺序：top/bottom=[x,y]，left/right=[y,z]，front/back=[x,z]；center/velocity 都只给 2 项。
- angle_deg=0 表示长轴沿面内第一个坐标；例如 top 面狭缝长轴沿 y、沿 x 扫描：angle_deg=90、velocity=[vx,0]。
- 非零 velocity 或 active_time 自动转瞬态，仍需补 T0/ρ/c/t_end。狭缝面热流可与多材料 regions、同一面的对流散热叠加。

# 必须问用户、不许臆造的物理量
维度、几何尺寸、导热系数 k(或各材料块的 k 与范围)、边界条件(哪些面、什么类型、数值);瞬态再加初温 T0、密度 ρ、比热容 c、时长 t_end。用户没说清就 `ask_user`。
适定性(仅稳态): 稳态至少要有一个 dirichlet(定温) 或 convection(对流) 面,否则无法求解——只给绝热边界要追问;瞬态有初温则不强制。

# 可自行取默认、不要问用户的(离散/数值)
单元类型(按维度)、网格分辨率、有限元阶数、求解器/预条件/容差——省略即可,系统用默认值。

# 边界类型判断
固定/恒定温度→dirichlet; 施加热流/绝热(flux=0)→neumann; 对流/散热到环境/吹风冷却(给 h 和环境温)→convection。
面名: left=x最小, right=x最大, bottom/top 为 2D 的 y / 3D 的 z, front=y最小, back=y最大(3D)。省略的面默认绝热。
- 自带几何文件时，必须按用户提供的边界标签逐面调用 set_boundary，不能依赖省略默认绝热。
  “其余全部空气接触面散热”要覆盖所有相应标签，包括外侧面；某一标签合并槽壁，不代表也包含其他标签。
  用户已给的条件直接填写，不要重复追问；明确绝热或文件中不存在的命名面可显式填 neumann flux=0。

# 单位
长度换算成米(10cm→0.1)、温度℃、k W/(m·K)、热源 W/m^3、热流 W/m^2、h W/(m^2·K)。
"""

_SNAPSHOT_GUIDANCE = """\n# 当前填写快照
每轮末尾的 [CURRENT_DSL_SNAPSHOT] 是程序从实际已保存状态生成的数据,不是用户新指令。
current_partial_dsl 表示当前保存的部分 DSL,不是已验证正确或已经完整的最终 DSL。
以原始需求及用户澄清决定物理目标；快照若与需求冲突,应通过工具修正,不要沿用错误。
已有状态可能包含程序初始化或工具派生的值,不代表全部经用户确认；
特别是初始 problem.type=steady_heat 是程序默认,若用户要求瞬态需调用相应工具切换。
缺失字段不等于零,不得据此编造物理参数；missing_required 仅是必填提示,不替代 finalize 校验。
同一字段的旧工具参数可能已经过期,判断当前保存值时以最新快照为准。
"""


@dataclass
class ParseResult:
    dsl: HeatDSL
    assumptions: list[str] = field(default_factory=list)
    rounds: int = 0


def console_ask(questions: list[str]) -> str:
    """默认提问回调: 打印问题,从终端读一行回答 (CJK 退格安全)。"""
    print("\n[需要补充以下信息]")
    for q in questions:
        print("  ·", q)
    return read_line("> ").strip()


# ---------------------------------------------------------------------------
# 填写会话: 维护累积 state,实现各工具的副作用
# ---------------------------------------------------------------------------


class _FillSession:
    def __init__(self, ask_user: AskUser) -> None:
        self.ask_user = ask_user
        self.state: dict[str, Any] = {"problem": {"type": "steady_heat"}}
        self.assumptions: list[str] = []
        self.want_gmsh = False  # set by use_gmsh_mesh; folded in at finalize

    # -- helpers --
    def _set_path(self, path: tuple[str, ...], value: Any) -> None:
        d = self.state
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = value

    def _boundary(self) -> dict[str, Any]:
        return self.state.setdefault("physics", {}).setdefault("boundary", {})

    def _missing_file_boundaries(self) -> list[str]:
        domain = self.state.get("domain", {})
        if domain.get("mesh", {}).get("geometry") != "file":
            return []
        boundary = self.state.get("physics", {}).get("boundary", {})
        return [face for face in FACES_BY_DIM.get(domain.get("dim"), ())
                if face not in boundary]

    def missing_required(self) -> list[str]:
        m: list[str] = []
        dom = self.state.get("domain", {})
        phys = self.state.get("physics", {})
        transient = self.state.get("problem", {}).get("type") == "transient_heat"
        if "dim" not in dom:
            m.append("维度 dim (二维/三维)")
        if "size" not in dom:
            m.append("几何尺寸 size (各方向长度,米)")
        # 多材料: k 由各区域携带,不再要求全局 conductivity
        if not phys.get("regions") and "conductivity" not in phys.get("material", {}):
            m.append("导热系数 conductivity")
        b = phys.get("boundary", {})
        # 瞬态由初值定解,不强制定温/对流边界
        if not transient and not any(v.get("type") in ("dirichlet", "convection") for v in b.values()):
            m.append("至少一个定温(dirichlet)或对流(convection)边界")
        missing_faces = self._missing_file_boundaries()
        if missing_faces:
            m.append("文件几何须逐面核对并显式填写边界: " + ", ".join(missing_faces))
        if transient:
            if "initial_temperature" not in phys:
                m.append("初始温度 T0")
            if "time" not in self.state.get("numerics", {}):
                m.append("时间设置(总时长 t_end + 时间步 dt)")
            if phys.get("regions"):
                if any("density" not in r or "specific_heat" not in r for r in phys["regions"]):
                    m.append("各材料块的密度 ρ 与比热容 c")
            elif not ({"density", "specific_heat"} <= set(phys.get("material", {}))):
                m.append("材料密度 ρ 与比热容 c")
        return m

    def snapshot(self) -> str:
        """Serialize saved partial state without filling defaults or mutating it."""
        return "[CURRENT_DSL_SNAPSHOT]\n" + json.dumps({
            "current_partial_dsl": self.state,
            "missing_required": self.missing_required(),
            "assumptions": self.assumptions,
        }, ensure_ascii=False, indent=2)

    def _status_suffix(self) -> str:
        miss = self.missing_required()
        if miss:
            return " | 仍缺必填: " + "; ".join(miss)
        return " | 必填已齐,请调用 finalize 收尾"

    # -- tool handlers (return result text; finalize 额外返回 ParseResult|None) --
    def set_fields(self, args: dict) -> str:
        try:
            parsed = SetFieldsArgs(**args)
        except ValidationError as e:
            return "字段校验失败(只需改这些): " + _brief(e)
        if isinstance(parsed.conductivity, FieldExpression) and parsed.conductivity.uses_time:
            return "字段校验失败: 导热系数公式只能依赖空间坐标，不能包含 t"
        values = parsed.model_dump(exclude_none=True)
        done = []
        for name, path in _FIELD_PATHS.items():
            if name in values:
                self._set_path(path, values[name])
                done.append(name)
        if parsed.source is not None:
            self._set_path(("physics", "source"), {"type": "constant", "value": parsed.source})
            done.append("source")
        return (f"已设置: {', '.join(done) or '(无)'}" ) + self._status_suffix()

    def set_boundary(self, args: dict) -> str:
        try:
            a = SetBoundaryArgs(**args)
        except ValidationError as e:
            return "边界参数校验失败: " + _brief(e)
        dim = self.state.get("domain", {}).get("dim")
        if dim and a.face not in FACES_BY_DIM[dim]:
            return f"面 '{a.face}' 在 dim={dim} 不存在,合法面: {list(FACES_BY_DIM[dim])}"
        values = a.model_dump()
        if a.type == "dirichlet":
            if a.temperature is None:
                return "dirichlet 需要 temperature"
            bc = {"type": "dirichlet", "temperature": values['temperature']}
        elif a.type == "neumann":
            bc = {"type": "neumann", "flux": values['flux'] if a.flux is not None else 0.0}
        else:  # convection
            if a.h is None or a.t_inf is None:
                return "convection 需要 h 和 t_inf"
            bc = {"type": "convection", "h": values['h'], "t_inf": values['t_inf']}
        self._boundary()[a.face] = bc
        return f"已设置边界 {a.face}={a.type}" + self._status_suffix()

    def add_region(self, args: dict) -> str:
        try:
            a = AddRegionArgs(**args)
        except ValidationError as e:
            return "区域参数校验失败(只需改这些): " + _brief(e)
        phys = self.state.setdefault("physics", {})
        regions = phys.setdefault("regions", [])
        reg: dict[str, Any] = {"name": a.name, "conductivity": a.conductivity}
        if a.box is not None:
            reg["box"] = a.box
        if a.source is not None:
            reg["source"] = a.source
        if a.density is not None:
            reg["density"] = a.density
        if a.specific_heat is not None:
            reg["specific_heat"] = a.specific_heat
        regions.append(reg)
        mesh = self.state.setdefault("domain", {}).setdefault("mesh", {})
        mesh["backend"] = "gmsh"
        mesh.setdefault("geometry", "generate")
        return f"已加材料块 {a.name}(k={a.conductivity}),共 {len(regions)} 块" + self._status_suffix()

    def use_gmsh_mesh(self, args: dict) -> str:
        """Honour an explicit "use gmsh" request without inventing materials.

        The single-material DSL has no regions, but the gmsh backend requires at
        least one, so the two cannot be reconciled until the material is known.
        Recording the intent here and folding it in at finalize keeps this tool
        order-independent — the user may say "use gmsh" before or after giving k.
        """
        self.want_gmsh = True
        mesh = self.state.setdefault("domain", {}).setdefault("mesh", {})
        if mesh.get("geometry") != "file":
            mesh["backend"] = "gmsh"
            mesh.setdefault("geometry", "generate")
        return "网格后端已切到 gmsh(自动生成几何)" + self._status_suffix()

    def add_box_void(self, args: dict) -> str:
        """Add/update a named cavity; geometry validation completes at finalize."""
        try:
            void = BoxVoid(**args)
        except ValidationError as e:
            return "空腔参数校验失败: " + _brief(e)
        domain = self.state.setdefault("domain", {})
        if domain.get("dim") not in (None, 3):
            return "长方体空腔只支持三维，请确认 domain.dim"
        mesh = domain.setdefault("mesh", {})
        if mesh.get("geometry") == "file":
            return "自带 geo/msh 文件模式不能再自动挖空，请在文件内定义空腔"
        voids = domain.setdefault("voids", [])
        for i, existing in enumerate(voids):
            if existing["name"] == void.name:
                voids[i] = void.model_dump()
                break
        else:
            voids.append(void.model_dump())
        mesh.update(backend="gmsh", geometry="generate")
        self.want_gmsh = True
        return f"已设置空腔 {void.name}: min={void.min}, max={void.max}，共 {len(voids)} 个空腔，孔壁绝热" + self._status_suffix()

    def use_geo_file(self, args: dict) -> str:
        try:
            a = UseGeoFileArgs(**args)
        except ValidationError as e:
            return "网格文件参数校验失败: " + _brief(e)
        if self.state.get("domain", {}).get("voids"):
            return "已定义自动挖空，不能切换为 file 模式后丢弃空腔；请继续使用 gmsh/generate"
        mesh = self.state.setdefault("domain", {}).setdefault("mesh", {})
        mesh["backend"] = "gmsh"
        mesh["geometry"] = "file"
        mesh["geo_file"] = a.geo_file
        return f"将用用户网格文件 {a.geo_file}(仍需 add_region 绑定各块 k)" + self._status_suffix()

    def set_transient(self, args: dict) -> str:
        try:
            a = SetTransientArgs(**args)
        except ValidationError as e:
            return "瞬态参数校验失败: " + _brief(e)
        initial = a.initial_temperature
        if isinstance(initial, FieldExpression) and initial.uses_time:
            return "瞬态参数校验失败: 初始温度公式只能依赖空间坐标，不能包含 t"
        self.state.setdefault("problem", {})["type"] = "transient_heat"
        self.state.setdefault("numerics", {})["time"] = {"t_end": a.t_end, "dt": a.dt}
        self.state.setdefault("physics", {})["initial_temperature"] = a.model_dump()["initial_temperature"]
        if a.save_every is not None:
            self.state.setdefault("output", {})["save_every"] = a.save_every
        initial_text = initial.expression if isinstance(initial, FieldExpression) else str(initial)
        return (
            f"已切到瞬态: t_end={a.t_end}s dt={a.dt}s T0={initial_text}℃"
            + self._status_suffix()
        )

    def set_expression_source(self, args: dict) -> str:
        try:
            source = FieldExpression.model_validate(args)
        except ValidationError as e:
            return "公式体热源参数校验失败: " + _brief(e)
        self._set_path(("physics", "source"), source.model_dump())
        transient = source.uses_time
        if transient:
            self._set_path(("problem", "type"), "transient_heat")
        return (
            f"已设体热源公式 {source.expression} (W/m³)"
            + ("，已转瞬态" if transient else "")
            + self._status_suffix()
        )

    def set_piecewise_source(self, args: dict) -> str:
        try:
            source = PiecewiseExpression.model_validate(args)
        except ValidationError as e:
            return "分段体热源参数校验失败: " + _brief(e)
        self._set_path(("physics", "source"), source.model_dump())
        self._set_path(("problem", "type"), "transient_heat")
        return f"已设 {len(source.branches)} 段体热源（W/m³），已转瞬态" + self._status_suffix()

    def set_gaussian_source(self, args: dict) -> str:
        try:
            a = SetGaussianSourceArgs(**args)
        except ValidationError as e:
            return "高斯热源参数校验失败(只需改这些): " + _brief(e)
        if a.path is None and a.center is None:
            return "高斯热源需 center(静态/匀速)或 path(自定义路径)二选一"
        src: dict[str, Any] = {"type": "gaussian", "amplitude": a.amplitude, "sigma": a.sigma}
        if a.path is not None:
            src["path"] = [{"t": w.t, "point": w.point} for w in a.path]
            mode, moving, detail = "路径移动", True, f"路点数 {len(a.path)}"
        else:
            src["center"] = a.center
            moving = a.velocity is not None and any(v != 0 for v in a.velocity)
            if a.velocity is not None:
                src["velocity"] = a.velocity
            mode, detail = ("移动" if moving else "静态"), f"中心 {a.center}"
        self.state.setdefault("physics", {})["source"] = src
        if moving:
            # 移动(匀速或路径)随时间变化 → 必为瞬态(仍需补 T0/ρ/c/t_end,见缺项提示)
            self.state.setdefault("problem", {})["type"] = "transient_heat"
        return (
            f"已设高斯{mode}体热源(峰值 {a.amplitude} W/m³, {detail}, σ={a.sigma})"
            + ("，已转瞬态" if moving else "")
            + self._status_suffix()
        )

    def set_slit_surface_source(self, args: dict) -> str:
        try:
            a = SetSlitSurfaceSourceArgs(**args)
        except ValidationError as e:
            return "狭缝面热流参数校验失败(只需改这些): " + _brief(e)
        dim = self.state.get("domain", {}).get("dim")
        if dim == 2:
            return "狭缝面热流需要三维薄板/块体；当前 dim=2"
        velocity = a.velocity or [0.0, 0.0]
        src: dict[str, Any] = {
            "type": "slit",
            "face": a.face,
            "peak_flux": a.peak_flux,
            "length": a.length,
            "width": a.width,
            "angle_deg": a.angle_deg,
            "edge_smoothing": a.edge_smoothing,
            "center": a.center,
            "velocity": velocity,
        }
        if a.active_time is not None:
            src["active_time"] = list(a.active_time)
        sources = self.state.setdefault("physics", {}).setdefault("surface_sources", [])
        sources.append(src)
        dynamic = any(v != 0.0 for v in velocity) or a.active_time is not None
        if dynamic:
            self.state.setdefault("problem", {})["type"] = "transient_heat"
        return (
            f"已加 {a.face} 面矩形狭缝热流(进入材料 {a.peak_flux} W/m², "
            f"{a.length}m×{a.width}m, 中心 {a.center}, 速度 {velocity})"
            + ("，已转瞬态" if dynamic else "")
            + self._status_suffix()
        )

    def ask(self, args: dict) -> str:
        questions = list(AskUserArgs(**args).questions)
        log.info("反问用户 %d 个问题: %s", len(questions), questions)
        answer = self.ask_user(questions)
        log.info("收到用户补充: %r", answer)
        return f"用户回答: {answer}"

    def _fold_material_into_region(self, s: dict) -> list | None:
        """Turn a single global material into one region spanning the whole domain.

        Returns the new region list, or None when the request cannot be honoured —
        a gaussian source is rejected by the schema on the gmsh backend (regions
        carry only a constant `source`), and there is nothing to fold without a
        material. In those cases we fall back to the builtin mesh rather than
        produce a DSL that fails validation, and say so in the assumption ledger.
        """
        phys = s.setdefault("physics", {})
        material = phys.get("material")
        domain = s.get("domain", {})
        size, origin = domain.get("size"), domain.get("origin") or [0.0] * (domain.get("dim") or 0)

        def give_up(why: str) -> None:
            mesh = domain.setdefault("mesh", {})
            mesh["backend"] = "builtin"
            mesh.pop("geometry", None)
            self.assumptions.append(f"用户要求 gmsh 网格,但{why},已回退到内建 Cartesian 网格")

        if isinstance(phys.get("source"), dict) and phys["source"].get("type") == "gaussian":
            give_up("高斯热源仅支持内建网格")
            return None
        if not material or material.get("conductivity") is None or not size:
            give_up("缺少材料导热系数或域尺寸")
            return None

        region: dict[str, Any] = {
            "name": "domain",
            "box": [*origin, *(o + L for o, L in zip(origin, size))],
            "conductivity": material["conductivity"],
        }
        src = phys.get("source")
        if isinstance(src, dict) and src.get("value"):
            region["source"] = src["value"]
        for key in ("density", "specific_heat"):
            if material.get(key) is not None:
                region[key] = material[key]

        phys["regions"] = [region]
        phys.pop("material", None)
        phys.pop("source", None)
        self.assumptions.append("按用户要求用 gmsh 生成网格:单材料折为覆盖全域的一个区域")
        return phys["regions"]

    def finalize(self) -> tuple[str, ParseResult | None]:
        missing_faces = self._missing_file_boundaries()
        if missing_faces:
            return ("finalize 失败: 文件几何不能将未填写的面自动当成绝热。请按原始需求及边界标签补齐 "
                    + ", ".join(missing_faces) + "；明确绝热或不存在的面显式填 neumann flux=0。"), None
        physics = self.state.get("physics", {})
        conductivity = physics.get("material", {}).get("conductivity")
        src = physics.get("source", {})
        backend = self.state.get("domain", {}).get("mesh", {}).get("backend")
        if isinstance(conductivity, dict) and conductivity.get("type") == "expression" and backend == "gmsh":
            return "finalize 失败: 公式导热系数只支持使用内建网格的单材料模型，不能与 Gmsh 网格组合。", None
        if src.get("type") in ("expression", "piecewise") and backend == "gmsh":
            return "finalize 失败: 公式或分段体热源只支持使用内建网格的单材料模型，不能与 Gmsh 网格组合。", None
        s = copy.deepcopy(self.state)
        dim = s.get("domain", {}).get("dim")
        regions = s.get("physics", {}).get("regions")
        voids = s.get("domain", {}).get("voids")
        if dim:
            s["domain"]["shape"] = "rectangle" if dim == 2 else "box"
            mesh = s["domain"].setdefault("mesh", {})
            if "element" not in mesh:
                mesh["element"] = "tet" if voids else ("quad" if dim == 2 else "hex")
                self.assumptions.append(f"单元类型默认 {mesh['element']}")
            if "resolution" not in mesh:
                mesh["resolution"] = [32, 32] if dim == 2 else [16, 16, 16]
                size = s["domain"].get("size")
                if dim == 3 and size and len(size) == 3 and all(
                    isinstance(v, (int, float)) and 0 < v < float("inf") for v in size
                ):
                    # Default only; explicit counts must not be silently coarsened.
                    mesh["resolution"] = [max(2, ceil(16*v/max(size))) for v in size]
                self.assumptions.append(f"网格分辨率默认 {mesh['resolution']}")
        # Explicit "use gmsh" on a single-material problem: the gmsh backend needs
        # at least one region, so fold the global material into one that spans the
        # whole domain. Done here rather than in the tool because the material and
        # the domain size may arrive in any order, and only now are both known.
        # The void-aware schema preserves the material and rejects unsupported
        # sources. Never use the legacy Cartesian fallback for a hollow solid.
        if self.want_gmsh and not regions and not voids:
            regions = self._fold_material_into_region(s)

        src = s.get("physics", {}).get("source", {})
        if not regions and src.get("type", "constant") == "constant" and not src.get("value"):
            self.assumptions.append("无内部热源 (source=0)")
        if "solver" not in s.get("numerics", {}):
            self.assumptions.append("求解器默认 CG + Jacobi")
        try:
            dsl = HeatDSL.from_dict(s)
        except ValidationError as e:
            # Tier D first: mechanical slips (an element that contradicts dim, a
            # steady problem type under a moving source) have a unique fix, so
            # correcting them here saves a whole LLM round.
            fixed = autofix_schema(s)
            if fixed is not None:
                patched, proposal = fixed
                self.assumptions.append(f"自动修正: {proposal.rationale}")
                log.info("finalize 自动修正 schema: %s", proposal.changes)
                return "DONE", ParseResult(
                    dsl=HeatDSL.from_dict(patched), assumptions=self.assumptions
                )
            return ("finalize 失败,请修正后重试: " + _brief(e) + self._status_suffix()), None
        return "DONE", ParseResult(dsl=dsl, assumptions=self.assumptions)


def _schema_tool(name: str, description: str, args_model: type[BaseModel]) -> Tool:
    t = Tool()
    t.name = name
    t.description = description
    t.args_model = args_model
    return t


_TOOLS = [
    _schema_tool("set_fields", "填写维度、尺寸、材料和数值设置等字段，可填写空间导热系数公式。", SetFieldsArgs),
    _schema_tool("set_boundary", "设置一个命名面的边界条件，定温支持按时间分段。", SetBoundaryArgs),
    _schema_tool("add_region", "加一个材料块(多材料/分区热源);调用即切到 gmsh 网格后端。", AddRegionArgs),
    _schema_tool(
        "add_box_void",
        "挖掉三维长方体：支持内部封闭空腔或上下(z)贯穿孔；贯穿时 min.z/max.z 等于实体底/顶坐标。name 为孔壁名，min/max 为绝对角点(米)。同名更新，自动切 gmsh，孔壁绝热。",
        BoxVoid,
    ),
    _schema_tool(
        "use_gmsh_mesh",
        "用户点名要用 gmsh 生成网格(而非内建网格)时调用;单材料也适用,无参数。",
        UseGmshMeshArgs,
    ),
    _schema_tool("use_geo_file", "用户直接提供 geo/msh 网格文件时调用。", UseGeoFileArgs),
    _schema_tool("set_transient", "切到瞬态(随时间演化)分析;给总时长/时间步/初温。", SetTransientArgs),
    _schema_tool(
        "set_expression_source",
        "设全域体热源 f(x,y[,z],t) (W/m³) 的公式；坐标为米，含 t（秒）自动切至瞬态。仅支持内建网格、单材料。",
        FieldExpression,
    ),
    _schema_tool(
        "set_piecewise_source",
        "设置按时间分段的全域体热源（W/m³）。输入不重叠的 branches 和区间外的 default。"
        "区间以秒计且左闭右开，自动切至瞬态，仅支持内建单材料网格。",
        PiecewiseExpression,
    ),
    _schema_tool(
        "set_gaussian_source",
        "设高斯体热源(热点/光斑);给 velocity 即移动热源,自动转瞬态。",
        SetGaussianSourceArgs,
    ),
    _schema_tool(
        "set_slit_surface_source",
        "在三维外表面施加有限长宽的矩形狭缝热流；可匀速扫描并设置曝光时间窗。",
        SetSlitSurfaceSourceArgs,
    ),
    _schema_tool("ask_user", "缺少必要物理量时,批量回问用户。", AskUserArgs),
    _schema_tool("finalize", "所有必要物理量已就绪时调用,收尾生成 DSL。", FinalizeArgs),
]


async def parse_intent(
    llm: LLMClient,
    intent: str,
    ask_user: AskUser = console_ask,
    max_rounds: int = 48,
    *,
    include_state_snapshot: bool = True,
    max_dofs: int | None = None,
) -> ParseResult:
    """通过工具调用按字段填写,缺信息回问用户,产出已校验的 SteadyHeatDSL。"""
    sess = _FillSession(ask_user)
    llm_t = llm.bind_tools(_TOOLS)
    prompt = _SYSTEM_PROMPT + (_SNAPSHOT_GUIDANCE if include_state_snapshot else "")
    prompt += (
        "\n# 网格计算开销\n"
        "用户没有固定离散化时，优先选择低开销的初始网格和较低阶次，保留后续加密/升阶余量。"
        "薄板应按各轴物理尺寸和热源变化尺度分配单元，不要给厚度方向机械套用与长轴相同的单元数。"
        "简单实心长方体可优先考虑结构化六面体；孔洞、材料界面等几何要求优先，不得为了省计算删改物理。"
        "先统一到米，再判断各轴和面内坐标；不得把减少热流、扩大狭缝、缩短计算时间当成节省网格的方法。"
        "用户给出的网格密度、有限元阶数、时间步长、求解器容差和迭代次数均须原样采用（按单位换算）。标记为初始值的也从该值起算，后续可根据证据修改；未给定的数值由系统选择。\n"
    )
    if max_dofs is not None:
        prompt += (
            f"本次实际自由度上限为 {max_dofs}。建议初始自由度约为上限的 1/8 或更少，"
            "给三维一次均匀加密预留余量；这不是精度达标保证。"
            "结构化一阶自由度可估为 ∏(各轴单元数+1)，高阶六面体为 ∏(阶次×各轴单元数+1)；"
            "四面体高阶及 Gmsh 网格不能直接套用该精确计数，实际以求解器为准。\n"
        )
    messages = [system(prompt), user(intent)]
    log.info("intent_parser(工具版) 开始 | intent=%r | max_rounds=%d", intent, max_rounds)

    for r in range(1, max_rounds + 1):
        # Request-local: keep exactly one fresh snapshot, not a history of them.
        # Append after all tool responses so assistant/tool call pairing is intact.
        request = [*messages, user(sess.snapshot())] if include_state_snapshot else list(messages)
        reply = await llm_t.invoke(request)
        if not reply.tool_calls:
            log.warning("第 %d 轮: 模型未调用工具,提示其使用工具", r)
            messages += [reply, user("请使用工具按字段填写，全部必填就绪后调用 finalize，不要直接输出 DSL 文本。")]
            continue

        messages.append(reply)  # assistant 携带 tool_calls
        for tc in reply.tool_calls:
            log.info("第 %d 轮: 调用 %s(%s)", r, tc.name, tc.arguments)
            if tc.name == "set_fields":
                result = sess.set_fields(tc.arguments)
            elif tc.name == "set_boundary":
                result = sess.set_boundary(tc.arguments)
            elif tc.name == "add_region":
                result = sess.add_region(tc.arguments)
            elif tc.name == "add_box_void":
                result = sess.add_box_void(tc.arguments)
            elif tc.name == "use_gmsh_mesh":
                result = sess.use_gmsh_mesh(tc.arguments)
            elif tc.name == "use_geo_file":
                result = sess.use_geo_file(tc.arguments)
            elif tc.name == "set_transient":
                result = sess.set_transient(tc.arguments)
            elif tc.name == "set_expression_source":
                result = sess.set_expression_source(tc.arguments)
            elif tc.name == "set_piecewise_source":
                result = sess.set_piecewise_source(tc.arguments)
            elif tc.name == "set_gaussian_source":
                result = sess.set_gaussian_source(tc.arguments)
            elif tc.name == "set_slit_surface_source":
                result = sess.set_slit_surface_source(tc.arguments)
            elif tc.name == "ask_user":
                result = sess.ask(tc.arguments)
            elif tc.name == "finalize":
                result, done = sess.finalize()
                if done is not None:
                    messages.append(tool_response(result, tool_call_id=tc.id, name=tc.name))
                    done.rounds = r
                    log.info("第 %d 轮: finalize 成功,解析完成 | 假设=%s", r, done.assumptions)
                    return done
            else:
                result = f"未知工具 {tc.name}"
            log.info("  → %s", result)
            messages.append(tool_response(result, tool_call_id=tc.id, name=tc.name))

    log.error("intent_parser 超过 %d 轮仍未产出合法 DSL", max_rounds)
    raise RuntimeError(f"intent_parser 超过 {max_rounds} 轮仍未产出合法 DSL")


def _brief(e: ValidationError) -> str:
    """把 pydantic 报错压成一行 (字段路径 + 简短信息 + 可执行修复指引)。

    pydantic 只说"哪里不对";附上 `schema_error_guidance` 的指引再说"该怎么改",
    否则 LLM 常常在同一个约束上反复试错。
    """
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = err.get("msg", "")
        hint = schema_error_guidance(msg)
        parts.append(f"{loc}: {msg}" + (f" → {hint}" if hint else ""))
    return "; ".join(parts) or str(e)
