# DSL、SANITY_CHECK 与 DIAGNOSE 现状功能总结

本文档总结当前 `agent-mfem` 中热仿真 Agent 已支持的 DSL 设计、编译/运行前 `SANITY_CHECK` 能力，以及 `DIAGNOSE` 阶段已能识别并进入纠错闭环的条目。

对应主要实现:

- `agent_mfem/dsl/schema.py`: DSL schema、硬校验、规范化输出
- `agent_mfem/dsl/render.py`: DSL 到 MFEM C++ 的确定性渲染、`field_map`、内嵌运行诊断输出
- `agent_mfem/dsl/sanity.py`: 运行前数值合理性检查
- `agent_mfem/diagnose.py`: 运行结果物理检查与规则诊断
- `agent_mfem/flow/pipeline.py`: `SANITY_CHECK -> RUN -> PHYS_CHECK -> DIAGNOSE -> REPAIR -> CONFIRM` 闭环编排
- `agent_mfem/agent/dsl_fixer.py`: 白名单约束下的 DSL 定向修复
- `agent_mfem/agent/diagnoser.py`: 可选 LLM 诊断增强

---

## 1. DSL 设计现状

### 1.1 设计原则

当前 DSL 的核心定位是: LLM 不直接生成 MFEM C++，而是填写一份结构化热仿真 DSL；后续由确定性 renderer 生成 C++。DSL 同时也是后续诊断和修复的唯一修改面。

已经体现的设计原则:

| 原则 | 当前实现 |
| --- | --- |
| 物理语义优先 | 边界使用 `left/right/top/...` 这样的命名面，不暴露 MFEM 数字 attribute |
| 分层结构 | 顶层划分为 `problem / domain / physics / numerics / output` |
| 自校验 | 类型、值域、维度一致性、面合法性、适定性、瞬态依赖项均在 schema 中检查 |
| 确定性代码生成 | 合法 DSL 由 `render()` 固定生成 MFEM C++，不让 LLM 直接写 MFEM API |
| 可反向定位 | renderer 产出 `field_map`，把 DSL 字段映射到 C++ 行区间，供编译错误定位 |

### 1.2 顶层结构

```json
{
  "problem": {},
  "domain": {},
  "physics": {},
  "numerics": {},
  "output": {}
}
```

| 层级 | 作用 | 当前支持 |
| --- | --- | --- |
| `problem` | 问题类型 | `steady_heat`、`transient_heat` |
| `domain` | 几何与网格 | 2D rectangle、3D box、builtin/gmsh 网格 |
| `physics` | 材料、热源、边界、初温 | 单材料、多材料 region、常数热源、高斯热源、三类边界 |
| `numerics` | FEM、求解器、时间推进 | H1 阶数、Krylov solver、Jacobi/none、Backward Euler |
| `output` | 结果输出 | ParaView collection 名称、瞬态保存间隔 |

### 1.3 `problem`

| 字段 | 类型/取值 | 说明 |
| --- | --- | --- |
| `problem.type` | `steady_heat` / `transient_heat` | 默认稳态；瞬态方程为 `rho c dT/dt = div(k grad T) + f` |

### 1.4 `domain`

| 字段 | 类型/取值 | 说明 |
| --- | --- | --- |
| `domain.dim` | `2` / `3` | 空间维度 |
| `domain.shape` | `rectangle` / `box` | 2D 必须是 rectangle，3D 必须是 box |
| `domain.size` | 长度为 dim 的正数列表 | 几何尺寸，所有分量必须大于 0 |
| `domain.origin` | 长度为 dim 的列表，可省略 | 下角点坐标；省略时自动填全 0 |
| `domain.mesh.element` | 2D: `quad/tri`; 3D: `hex/tet` | 单元类型与维度强绑定 |
| `domain.mesh.resolution` | 长度为 dim 的正整数列表 | 每轴网格数；builtin 为实际划分数，gmsh 为密度提示 |
| `domain.mesh.refine` | 非负整数 | 均匀加密次数 |
| `domain.mesh.backend` | `builtin` / `gmsh` | `builtin` 用 MFEM Cartesian 网格；`gmsh` 用外部/生成网格 |
| `domain.mesh.geometry` | `generate` / `file` | gmsh 后端专用；自动生成 `.geo` 或读取用户文件 |
| `domain.mesh.geo_file` | 字符串，可空 | `geometry=file` 时必填，可指向 `.geo` 或 `.msh` |
| `domain.mesh.msh_file` | 字符串，默认 `mesh.msh` | C++ 运行时加载的 `.msh` 文件名 |

### 1.5 `physics`

#### 单材料

| 字段 | 说明 |
| --- | --- |
| `physics.material.conductivity` | 导热系数 `k > 0` |
| `physics.material.density` | 密度 `rho > 0`，瞬态必填 |
| `physics.material.specific_heat` | 比热 `c > 0`，瞬态必填 |

`builtin` 后端必须有 `physics.material`；如果使用 `physics.regions`，则 `material/source` 被 region 参数取代。

#### 体热源

当前 `physics.source` 是判别联合:

| 类型 | 字段 | 支持范围 |
| --- | --- | --- |
| `constant` | `value` | 全域常数体热源，默认 0 |
| `gaussian` | `amplitude`、`sigma`、位置参数 | 局部高斯体热源，要求 builtin 后端 |

高斯热源支持三种位置模式:

| 模式 | 字段 | 说明 |
| --- | --- | --- |
| 静态 | `center` | 稳态/瞬态均可 |
| 匀速移动 | `center + velocity` | 速度非零时必须为瞬态 |
| 自定义路径 | `path=[{t, point}, ...]` | 分段线性插值，至少 2 个路点，时间严格递增，必须为瞬态 |

#### 多材料/分区热源

`physics.regions` 用于 gmsh 后端:

| 字段 | 说明 |
| --- | --- |
| `name` | 材料块名称，也会成为 gmsh Physical group 名 |
| `box` | 轴对齐盒子；`generate` 模式下用于自动几何生成 |
| `conductivity` | 该块导热系数 `k > 0` |
| `source` | 该块体热源，默认 0 |
| `density` / `specific_heat` | 瞬态多材料必填 |

`generate` 模式支持:

- 拼满式分区: 所有 region 都带 `box`，共同覆盖整个 domain
- 基体 + 内嵌块: 最多一个 region 省略 `box` 作为背景，其余带 `box` 的 region 作为内嵌块
- `tiling.py` 会拒绝越界、重叠、空洞、多个背景块

#### 边界条件

边界通过命名面指定:

| 维度 | 合法面 |
| --- | --- |
| 2D | `left`、`right`、`bottom`、`top` |
| 3D | `left`、`right`、`front`、`back`、`bottom`、`top` |

支持的边界类型:

| 类型 | 字段 | 物理含义 |
| --- | --- | --- |
| `dirichlet` | `temperature` | 固定温度 |
| `neumann` | `flux`，默认 0 | 外向热流；`0` 表示绝热 |
| `convection` | `h`、`t_inf` | Robin 对流散热 |

省略的面会自动补为绝热 Neumann。

### 1.6 `numerics`

| 字段 | 类型/取值 | 说明 |
| --- | --- | --- |
| `numerics.fem.order` | `>= 1` | H1 有限元阶数，默认 1 |
| `numerics.solver.type` | `cg/gmres/bicgstab` | Krylov 求解器，默认 `cg` |
| `numerics.solver.preconditioner` | `none/jacobi` | 默认 `jacobi` |
| `numerics.solver.tol` | `> 0` | 相对容差，默认 `1e-8` |
| `numerics.solver.max_iter` | `> 0` | 最大迭代次数，默认 1000 |
| `numerics.time.t_end` | `> 0` | 瞬态总时长 |
| `numerics.time.dt` | `> 0` | 瞬态时间步 |
| `numerics.time.scheme` | `backward_euler` | 当前仅支持后向欧拉 |

### 1.7 `output`

| 字段 | 说明 |
| --- | --- |
| `output.name` | ParaView collection 名称，默认 `solution` |
| `output.save_every` | 瞬态每多少步保存一帧，默认 10 |

### 1.8 DSL 硬校验条目

以下属于 schema 级硬约束，不通过则不会进入渲染/运行:

| 类别 | 规则 |
| --- | --- |
| 维度与几何 | `domain.size/origin/resolution` 长度必须等于 `dim` |
| 正值约束 | 尺寸、网格数、导热系数、密度、比热、对流系数、容差、时间步等必须为正 |
| 维度与单元 | 2D 只能 `rectangle + quad/tri`；3D 只能 `box + hex/tet` |
| 后端约束 | `builtin` 不允许 `physics.regions`；`gmsh` 需要 region 或用户网格文件 |
| region 拓扑 | 自动几何中 region 不得越界、重叠、留空；最多一个背景块 |
| 边界面 | 面名必须属于当前维度；省略面自动补绝热 |
| 稳态适定性 | 稳态至少需要一个 `dirichlet` 或 `convection`；纯 Neumann 稳态拒绝 |
| 瞬态必填 | 瞬态必须有 `numerics.time`、`initial_temperature`、所有材料的 `density/specific_heat` |
| 高斯源 | `center/path` 互斥；路径至少 2 点且时间递增；位置维度等于 `domain.dim` |
| 高斯源与后端 | 当前高斯源只支持单材料 builtin，不支持和 `physics.regions` 叠加 |
| 移动源 | 匀速移动或路径高斯源必须为 `transient_heat` |

---

## 2. SANITY_CHECK 现状

### 2.1 节点定位

`SANITY_CHECK` 是 schema 之后、实际 RUN 之前的定量检查层。它不判断 DSL 是否“合法”，而是判断合法 DSL 是否在数值上足够可靠。

当前 Flow 中的行为:

| 情况 | 当前路由 |
| --- | --- |
| 无 issue | 记录 `SANITY_CHECK -> ok`，继续 `RUN` |
| `suggestion` | 记录建议，当前不会自动触发 `SANITY_REPAIR`，继续 `RUN` |
| `warning` | 如果有 LLM 且未超过 `max_sanity_attempts`，进入 `SANITY_REPAIR`；否则继续 `RUN` |
| `error` | 当前没有已实现的 error 条目；若未来出现 error，会进入 halt 或要求修复确认 |

### 2.2 当前已支持检查

#### 网格各向异性

实现函数: `check_mesh_anisotropy(dsl)`

适用条件:

- 2D/3D 均适用
- builtin/gmsh 都按 `domain.mesh.resolution` 估计每轴 cell size
- 这里的“各向异性”指网格尺度拉伸，不是材料导热张量各向异性；当前 DSL 的 `conductivity` 仍是标量

核心指标:

```text
aspect_ratio = max(cell_size_i) / min(cell_size_i)
```

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 当前建议 |
| --- | --- | --- | --- | --- | --- |
| `mesh_anisotropy_high` | `suggestion` / `warning` | `aspect_ratio > 5` 给 suggestion，`>= 10` 给 warning | `domain.mesh.resolution` | `domain.mesh.resolution` | 加密粗网格方向，使目标 aspect ratio 不超过 5 |
| `anisotropic_mesh_solver_risk` | `warning` | `aspect_ratio >= 8` 且 solver 无预条件或 `max_iter < 1000` | `numerics.solver` | `numerics.solver` | 建议 `preconditioner=jacobi`，并把 `max_iter` 提高到至少 1000 |

resolution 建议采用“只加密粗方向、不自动降低细方向”的保守策略:

```text
h_min = min(cell_size_i)
h_max_allowed = target_aspect * h_min
resolution_i >= ceil(size_i / h_max_allowed)
```

#### 高斯热源网格分辨率

实现函数: `check_gaussian_source_resolution(dsl)`

适用条件:

- `physics.source.type == "gaussian"`
- 稳态/瞬态均适用
- builtin/gmsh 都按 `domain.mesh.resolution` 估计单元尺寸

核心指标:

```text
cells_per_sigma = sigma / max(cell_size_i)
```

也就是用最粗方向的网格尺寸判断高斯热源是否被足够解析。

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 当前建议 |
| --- | --- | --- | --- | --- | --- |
| `gaussian_underresolved` | `warning` | `cells_per_sigma < 3` | `physics.source.sigma` | `domain.mesh.resolution` | 将各轴分辨率提高到约 5 cells/sigma |
| `gaussian_resolution_margin` | `suggestion` | `3 <= cells_per_sigma < 5` | `domain.mesh.resolution` | `domain.mesh.resolution` | 建议进一步加密，提高热点峰值可信度 |

注意:

- 修复建议优先改 `domain.mesh.resolution`
- 不应为了通过检查而擅自修改用户给定的物理宽度 `physics.source.sigma`

#### 材料参数量程 (R1)

实现函数: `check_material_range(dsl)`

定位: 这是**单位错误探针**，不是物理硬界。`schema.py` 已保证材料参数为正，本检查补上它管不到的
**量级错误**——例如把导热系数 50 W/(m·K) 误填成 50000（米/毫米、W/mW 之类单位滑移）。

适用条件:

- 稳态/瞬态均适用
- 单材料查 `physics.material`；多材料逐个查 `physics.regions[i]`
- 仅在字段存在时检查（`density`/`specific_heat` 稳态可缺省）

典型固体量程（可调参数，非硬界）:

| 属性 | 典型区间 | 单位 | 参考端点 |
| --- | --- | --- | --- |
| `conductivity` | `[0.01, 500]` | W/(m·K) | 气凝胶 ~0.02 … 银 ~430 |
| `density` | `[1, 25000]` | kg/m³ | 轻质泡沫 … 锇 ~22600 |
| `specific_heat` | `[100, 5000]` | J/(kg·K) | 重金属 ~130 … 轻质固体 |

两档严重度（`_MATERIAL_EXTREME_FACTOR = 10`）:

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 设计要点 |
| --- | --- | --- | --- | --- | --- |
| `material_out_of_range` | `suggestion` | 超出区间但在 10× 以内 | 该属性路径 | 无（不代填） | 可能是异材料而非错误，不打扰修复循环 |
| `material_out_of_range` | `warning` | 超出区间且 > 10× | 该属性路径 | 无（不代填） | 几乎必为单位错，交修复循环重标定 |

关键设计判断:

- **只标记、不代填**: `suggestion=None`。正确的材料值是用户领域知识，系统无法臆测；
  自动把 50000 截到 500 是物理错误而非修复。issue 只报出典型区间与偏离倍数，
  由用户或 LLM 修复器据此重标定单位。
- 受疑字段即该属性点路径（如 `physics.material.conductivity`、`physics.regions.0.conductivity`），
  进入 `SANITY_REPAIR` 白名单时按前缀匹配放行。

可复现用例(通过 `demo/flow_demo.py`):

```bash
# 1) 造一个单位错 DSL: 把 steady_heat_2d 的 k=50 误填成 50000
python -c "import json;d=json.load(open('examples/steady_heat_2d.json'));\
d['physics']['material']['conductivity']=50000.0;\
json.dump(d,open('/tmp/bad_k.json','w'))"

# 2) 只跑 VALIDATE + SANITY_CHECK 看 R1 触发(不需 LLM/MFEM)
python demo/flow_demo.py --sanity-only /tmp/bad_k.json
#   → ⚠ warning  material_out_of_range  [physics.material.conductivity]
#     Conductivity is 50000 W/(m·K), about 100x above the typical solid range ...

# 3) 走完整闭环(需 .env 里的 LLM 凭据 + MFEM): 检测 → 修复 → 重跑 → DONE
#    用已 committed 的坏样例(见 demo/faulty/README.md), 比 /tmp 更可复现
python demo/flow_demo.py --yes demo/faulty/L1_material_unit_error.json
#   轨迹: SANITY_CHECK(warnings=1) → SANITY_REPAIR(conductivity=50.0) → SANITY_CHECK(ok) → RUN → DONE ✅
# NL 版(同一个单位错写进自然语言, PARSE 忠实产出 k=50000 后被 SANITY 捕获):
python demo/flow_demo.py --yes "二维0.1米见方钢板，导热系数50000 W/(m·K)，左边100摄氏度，右边0摄氏度，上下两边绝热，求稳态温度分布"
```

自动化单测: `tests/test_sanity.py::MaterialRangeTest`（正常无告警、单位错 warning 且不代填、
轻微超范围 suggestion、低于下界 warning、region 路径定位、瞬态 density），运行
`python -m unittest tests.test_sanity`。

#### 瞬态时间步精度 (R2)

实现函数: `check_transient_time_step(dsl)`

定位: 生成的 C++ 用**后向欧拉（隐式）**，它**无条件稳定**——dt 再大也不会数值爆炸。
所以 R2 **不是** CFL/稳定性检查，而是隐式格式照样会犯、且不报错的两件事:
**时间精度**（dt 过大 → 瞬态过程被抹平，末态稳态解仍对）与**成本**（dt 过小 → 步数爆炸）。

适用条件:

- 仅瞬态（`problem.type == "transient_heat"` 且存在 `numerics.time`），稳态直接跳过
- 多材料取扩散最快的块 `α_max = max(k/(ρc))`，网格取最小 `h_min`——最保守（Fo 最大）的角
- 单材料查 `physics.material`，多材料遍历 `physics.regions`

两个核心指标:

```text
Fo = α·dt / h_min²          # 网格 Fourier 数：一步跨越几个"网格扩散时间"
n_steps = t_end / dt         # 总步数（成本）
```

物理直觉: 一步热扩散长度 = √(α·dt) = √Fo · h，即每步热锋面推进 √Fo 个网格。
Fo≈1 逐格追踪（时间分辨良好）；Fo≈362 时每步跨约 19 个网格，瞬态被完全抹平。

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 当前建议 |
| --- | --- | --- | --- | --- | --- |
| `time_step_underresolved` | `suggestion` | `Fo > 25`（且 ≤ 200） | `numerics.time.dt` | `numerics.time.dt` | 反解 `dt = Fo_target·h²/α`（目标 Fo≈10） |
| `time_step_underresolved` | `warning` | `Fo > 200` | `numerics.time.dt` | `numerics.time.dt` | 同上；reason 里附带采纳后的步数 |
| `time_steps_excessive` | `suggestion` | `n_steps > 5e4`（且 ≤ 5e5） | `numerics.time.dt` | `numerics.time.dt` | 提示 dt 过小/t_end 过长，增大 dt 或缩短 t_end |
| `time_steps_excessive` | `warning` | `n_steps > 5e5` | `numerics.time.dt` | `numerics.time.dt` | 同上 |

关键设计判断:

- **与 R1 相反，R2 能给出建议值**: 正确 dt 可由目标 Fo 反解 `dt = Fo_target·h²/α`，
  所以 issue 带 `suggestion.value`；SANITY_REPAIR 直接采纳（比 R1 的"只标记不代填"更确定）。
- **张力一并报出**: 为精度调小 dt 会推高 n_steps，建议 reason 里同时给出采纳后的步数，
  让用户看到"精度 ↔ 成本"的权衡，而非闷头改。
- **可泛化到显式格式**: 同一个 Fo，若将来加入显式欧拉就从"精度软指标"变成"硬稳定界"
  （显式要求 Fo ≤ 1/2）；R2 的 metric 天然向显式泛化。

可复现用例(通过 `demo/flow_demo.py`):

```bash
# 只跑 VALIDATE + SANITY_CHECK 看 R2 触发(不需 LLM/MFEM)
python demo/flow_demo.py --sanity-only demo/faulty/L1_time_step_error.json
#   → ⚠ warning  time_step_underresolved  [numerics.time.dt]
#     Time step is large for this mesh: cell Fourier number Fo = α·dt/h² = 362.4 ...

# 完整闭环(需 .env + MFEM): 检测 → 修复 → 重跑 → DONE
python demo/flow_demo.py --yes demo/faulty/L1_time_step_error.json
#   轨迹: SANITY_CHECK(warnings=1) → SANITY_REPAIR(dt≈1.38, Fo→10) → SANITY_CHECK(ok) → RUN → DONE ✅
# NL 版(同一个时间步错误写进自然语言, PARSE 忠实产出 dt=50 后被 SANITY 捕获):
python demo/flow_demo.py --yes "二维0.1米见方铜板，导热系数400 W/(m·K)，密度8960 kg/m³，比热容385 J/(kg·K)，左边固定500摄氏度，右边固定20摄氏度，上下两边绝热，初始温度20摄氏度，做瞬态热仿真，总时长100秒，时间步长50秒"
```

自动化单测: `tests/test_sanity.py::TransientTimeStepTest`（良分辨无告警、dt 过大 warning 且带建议 dt、
中等 dt suggestion、dt 过小步数爆炸 warning、建议 dt 命中目标 Fo、稳态跳过），运行
`python -m unittest tests.test_sanity`。

#### 移动热源步长 (R3)

实现函数: `check_moving_source_step(dsl)`

定位: 移动高斯热源（`velocity` 或 `path`）每步在中心处沉积一个宽度 σ 的热斑。若中心
一步移动 ≫ σ，相邻热斑不再重叠,扫描轨迹会**断成一串珠子**(bead/alias)而非连续尾迹。
这是移动源的**时间分辨率**检查,与已有的高斯**空间分辨率**检查(cells_per_sigma)互补。

适用条件:

- 仅瞬态且热源为移动高斯源(`velocity` 非零,或给了 `path`);静态高斯源/常数源跳过
- 速度取法: `velocity` 为常数速率;`path` 取最快段 `max(段长/段时长)`(beading 最严重处最保守)

核心指标:

```text
displacement_per_step = speed · dt
ratio = displacement_per_step / σ      # 每步移动几个 σ
```

物理直觉: 热斑显著范围约 ±2σ。ratio≤1 相邻热斑强重叠(平滑);ratio≈3 中心相距 3σ、仅尾部相接(起珠)。

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 当前建议 |
| --- | --- | --- | --- | --- | --- |
| `moving_source_understepped` | `suggestion` | `1σ < ratio ≤ 3σ` /步 | `numerics.time.dt` | `numerics.time.dt` | 反解 `dt = 0.5σ/speed`(每步 ~0.5σ) |
| `moving_source_understepped` | `warning` | `ratio > 3σ` /步 | `numerics.time.dt` | `numerics.time.dt` | 同上;reason 附采纳后的步数 |

关键设计判断:

- **修 dt 不修 σ**: σ 是用户的物理光斑宽,不能为过检查而改(与 R1 同源)。issue 带 `suggestion.value=dt`,SANITY_REPAIR 直接采纳(与 R2 一样是确定性建议)。
- **与 R2 正交**: R2(Fourier 数)管扩散时间精度,R3 管移动源的空间步长;两者都作用于 `dt`,取更严者为准。移动源问题两条都可能触发。
- **与空间高斯检查互补**: `gaussian_underresolved` 管"σ 是否被网格解析"(空间),R3 管"σ 尺度的运动是否被 dt 解析"(时间)。NL 里网格默认偏粗时两者会一起被修(resolution + dt)。

可复现用例(通过 `demo/flow_demo.py`):

```bash
# 只跑 SANITY_CHECK 看 R3 触发(不需 LLM/MFEM)
python demo/flow_demo.py --sanity-only demo/faulty/L1_moving_source_step_error.json
#   → ⚠ warning  moving_source_understepped  [numerics.time.dt]
#     Moving heat source jumps 0.02 m per step ≈ 4.0σ ...

# 完整闭环(需 .env + MFEM): 检测 → 修复 → 重跑 → DONE
python demo/flow_demo.py --yes demo/faulty/L1_moving_source_step_error.json
#   轨迹: SANITY_CHECK(warnings=1) → SANITY_REPAIR(dt=0.125, 0.5σ/步) → SANITY_CHECK(ok) → RUN → DONE ✅
```

自动化单测: `tests/test_sanity.py::MovingSourceStepTest`(细步无告警、快源大步 warning 且带建议 dt、
中等 suggestion、静态源跳过、path 取最快段、建议 dt 命中 0.5σ/步),运行
`python -m unittest tests.test_sanity`。

#### 内嵌小块分辨率 (R4)

实现函数: `check_region_resolution(dsl)`

定位: 多材料(gmsh 后端)把内嵌 `box` 小块放进基体。若网格相对小块过粗,块几乎"吃"不进网格——
形状被量化、内部温度场与材料反差都不可信。这是**分区几何的空间分辨率**检查。

适用条件:

- 仅多材料(`physics.regions` 非空,即 gmsh 后端)
- 只查带 `box` 的内嵌块;不带 box 的背景基体填满全域,恒被解析,跳过
- 网格尺寸沿用 `domain.size/resolution`(gmsh 视作密度提示,与各向异性/高斯检查一致)

核心指标:

```text
cells_across = min over 各轴 ( box_extent_i / cell_size_i )     # 最小块沿最细方向跨几个网格
```

取所有内嵌块里 `cells_across` 最小的那个(最难解析处)判级。

| code | level | 触发条件 | 受疑字段 | 建议修改字段 | 当前建议 |
| --- | --- | --- | --- | --- | --- |
| `region_underresolved` | `suggestion` | `2 ≤ cells_across < 4` | `physics.regions.{i}.box` | `domain.mesh.resolution` | 反解 `res_k = ceil(L_k·4/extent_k)`,每块每轴 ≥4 网格 |
| `region_underresolved` | `warning` | `cells_across < 2` | `physics.regions.{i}.box` | `domain.mesh.resolution` | 同上 |

建议分辨率取法(只加密、不降低现有):

```text
res_k = max( 现有 res_k, max over 各内嵌块 ceil(size_k · target_cells / box_extent_k) )
```

关键设计判断:

- **修网格不修 box**: box 是用户的物理几何,不能为过检查而缩放(与 R1/R3 同源)。issue 的受疑字段是最小块的 `box`,建议字段是 `domain.mesh.resolution`。
- **只针对小块**: 拼满式大分区(如上下分层各占半域)`cells_across` 很大,不会误报;仅真正的小内嵌块触发。
- **与高斯空间检查同族**: 都是"特征尺寸 / 网格尺寸"的分辨率判据,建议都落在 `domain.mesh.resolution`。

可复现用例(通过 `demo/flow_demo.py`):

```bash
# 只跑 SANITY_CHECK 看 R4 触发(不需 LLM/MFEM/gmsh)
python demo/flow_demo.py --sanity-only demo/faulty/L1_region_resolution_error.json
#   → ⚠ warning  region_underresolved  [physics.regions.1.box]
#     Inclusion 'chip' spans only 1.0 cells across its smallest side ...

# 完整闭环(需 .env + MFEM + gmsh): 检测 → 修复 → gmsh 重划 → 重跑 → DONE
python demo/flow_demo.py --yes demo/faulty/L1_region_resolution_error.json
#   轨迹: SANITY_CHECK(warnings=1) → SANITY_REPAIR(resolution=[40,40]) → SANITY_CHECK(ok) → RUN → DONE ✅
```

自动化单测: `tests/test_sanity.py::RegionResolutionTest`(良分辨无告警、1 网格小块 warning、
中等 suggestion、单材料跳过、拼满式大块不误报、建议分辨率命中 ≥4 网格),运行
`python -m unittest tests.test_sanity`。

### 2.3 SANITY_REPAIR 机制

当存在 `warning/error` 且允许 LLM 参与时，Flow 会把 sanity issue 包装为一个 `Diagnosis`:

| Diagnosis 字段 | 当前内容 |
| --- | --- |
| `phase` | `sanity` |
| `category` | `A` |
| `klass` | issue code 列表，例如 `gaussian_underresolved` |
| `evidence` | issue 的 JSON 结构，含 metric/value/threshold/suggestion |
| `suspect_fields` | 优先取 issue.suggestion.field，否则取 issue.field |
| `root_cause` | 运行前定量 sanity check 发现 DSL 数值设置可能不可靠 |

随后复用 `dsl_fixer.repair()`:

- LLM 只能修改 `suspect_fields` 白名单内字段
- 修改后必须重新通过 `HeatDSL.from_dict`
- 修复结果需要 `SANITY_CONFIRM`
- 确认后回到 `SANITY_CHECK` 再检查一次

---

## 3. DIAGNOSE 现状

### 3.1 输入信号

`DIAGNOSE` 使用的主要输入包括:

| 输入 | 来源 | 用途 |
| --- | --- | --- |
| `RunReport.phase` | `runner.probe_dsl()` | 判断失败发生在 compile、run 还是 done 后的 physical check |
| `compile_log` | C++ 编译器 stderr | 编译失败时提取 `.cpp:<line>:` 行号 |
| `field_map` | `render(dsl).field_map` | 编译行号反查 DSL 字段 |
| `stdout/stderr/returncode/timed_out` | 运行探针 | 判断崩溃、超时、运行失败证据 |
| `diag` JSON | 生成 C++ 内嵌输出 | 判断收敛、温度范围、非有限值、网格/属性数量 |
| `PhysCheck` | `phys_check(diag, dsl)` | 判断物理合理性失败类别 |

### 3.2 DIAG JSON 当前字段

稳态输出的诊断字段:

| 字段 | 含义 |
| --- | --- |
| `converged` | 求解器是否收敛 |
| `iterations` | 迭代次数 |
| `final_residual` | 最终残差 |
| `ndofs` | true dofs 数量 |
| `num_elements` | 网格单元数 |
| `num_materials` | MFEM element attribute 最大值 |
| `num_bdr_attr` | boundary attribute 最大值 |
| `nonfinite_nodes` | 温度场是否存在非有限值 |
| `T_min/T_max/T_mean` | 温度最小值、最大值、均值 |

瞬态额外包含:

| 字段 | 含义 |
| --- | --- |
| `steps` | 时间步数 |
| `last_iterations` | 最后一步迭代次数 |
| `last_residual` | 最后一步残差 |
| `t_final` | 终止时间 |

### 3.3 PHYS_CHECK 支持的物理检查

`PHYS_CHECK` 只在 `RunReport.phase == "done"` 时执行。

| 检查项 | 触发失败 | 失败标记 |
| --- | --- | --- |
| DIAG 是否存在 | 无诊断块 | `no_diag` |
| 非有限温度 | `nonfinite_nodes > 0` | `nonfinite_nodes=...` |
| 求解器收敛 | `converged == false` | `not_converged` |
| 无源纯导热最大值原理 | 无体热源时，温度超出 Dirichlet/Convection 温度包络 | `out_of_bounds` |
| 温度爆炸 | 有源问题中 `abs(T_min)` 或 `abs(T_max)` 超过 `1e7` | `blowup` |

最大值原理使用的边界温度:

- `dirichlet.temperature`
- `convection.t_inf`

体热源判断:

- 多材料: 任一 `region.source != 0`
- 高斯源: `amplitude != 0`
- 常数源: `value != 0`

### 3.4 规则 DIAGNOSE 支持的纠错条目

当前规则诊断的输出统一为:

```python
Diagnosis(
    phase="compile|run|physical",
    category="A|B|C",
    klass="...",
    evidence="...",
    suspect_fields=[...],
    root_cause=""
)
```

其中:

- `category=A`: 可通过修改 DSL 修复，进入 `REPAIR`
- `category=B`: 能力缺口，停止闭环，交还人工
- `category=C`: 框架/render bug，停止闭环，交给开发者

当前规则层实际支持的条目如下。

| 阶段 | klass | category | 触发条件 | evidence | suspect_fields | 后续动作 |
| --- | --- | --- | --- | --- | --- | --- |
| `compile` | `compile_error` | `C` | 合法 DSL 渲染后的 C++ 编译失败 | 编译日志尾部 | 通过 `field_map` 反查到的 DSL 字段 | 不进入自动 DSL 修复；判为 renderer/MFEM API 适配问题 |
| `run` | `timeout` | `A` | 可执行程序运行超时 | `execution timed out` | `numerics.solver.type`、`numerics.solver.preconditioner`、`numerics.solver.tol`、`numerics.solver.max_iter`、`domain.mesh.resolution` | 允许调 solver 或降低网格规模 |
| `run` | `crash` | `A` | 程序非正常退出、无可解析 DIAG | runtime stderr 或 exit code | `physics.boundary`、`numerics.solver.type`、`numerics.solver.preconditioner`、`numerics.solver.tol`、`numerics.solver.max_iter` | 允许检查边界或 solver |
| `physical` | `not_converged` | `A` | DIAG 显示 `converged=false` | `not_converged (iters=..., res=...)` | `numerics.solver.type`、`numerics.solver.preconditioner`、`numerics.solver.tol`、`numerics.solver.max_iter` | 允许换 solver/preconditioner、放宽 tol 或增加 max_iter |
| `physical` | `nan` | `A` | 出现非有限温度或温度爆炸 | `nonfinite_nodes=...` 或 `blowup T=[...]` | 单材料: `physics.material`、`physics.source`、`physics.boundary`、solver 字段；多材料: `physics.regions`、`physics.boundary`、solver 字段 | 允许修材料/热源/边界/solver |
| `physical` | `out_of_bounds` | `A` | 无源纯导热结果超出边界温度包络，或其他物理检查失败默认归类 | `out_of_bounds T=[...] expected~[...]` | 单材料: `physics.boundary`、`physics.material`、`physics.source`；多材料: `physics.boundary`、`physics.regions` | 允许修边界、材料或热源 |

### 3.5 字段白名单映射

当前规则 `_suspect()` 的字段映射:

| klass | 可修改字段白名单 |
| --- | --- |
| `timeout` | solver 四字段 + `domain.mesh.resolution` |
| `not_converged` | solver 四字段 |
| `nan` | 材料/热源或 regions + `physics.boundary` + solver 四字段 |
| `out_of_bounds` | `physics.boundary` + 材料/热源或 regions |
| `crash` | `physics.boundary` + solver 四字段 |
| `compile_error` | 通过 `field_map` 定位字段，但 category 为 C，不自动修 DSL |

solver 四字段指:

- `numerics.solver.type`
- `numerics.solver.preconditioner`
- `numerics.solver.tol`
- `numerics.solver.max_iter`

材料/热源字段指:

- 单材料: `physics.material`、`physics.source`
- 多材料: `physics.regions`

### 3.6 REPAIR 纠错护栏

所有 `category=A` 的诊断才允许进入 `REPAIR`。当前修复机制有三层护栏:

| 护栏 | 说明 |
| --- | --- |
| 白名单路径 | `dsl_fixer.apply_patch()` 只允许修改 `Diagnosis.suspect_fields` 下的字段 |
| schema 重校验 | 修改后的 dict 必须重新通过 `HeatDSL.from_dict()` |
| 用户确认 | `CONFIRM` 或 `SANITY_CONFIRM` 确认后才覆盖当前 DSL |

这意味着即使 LLM 提出补丁，也不能绕过 DSL schema 或任意改动无关字段。

### 3.7 可选 LLM 诊断增强

当 `llm_diagnose=True` 时，规则诊断之后会调用 `refine_diagnosis()`。该增强层读取:

- 当前 DSL
- 规则诊断结果
- DIAG JSON
- 编译/运行日志尾部
- gmsh `.geo` 文本，若存在

它可以增强的方向:

| 能力 | 说明 |
| --- | --- |
| 重判 A/B/C | 识别真正可修 DSL、能力缺口、框架 bug |
| 更细定位 | 例如 region box 重叠/留缝、命名面与 Physical group 对不上、退化几何 |
| 给出根因 | 填写 `root_cause`，供 REPAIR 提示和用户确认使用 |
| 更新白名单 | LLM 输出的 `suspect_fields` 会成为 REPAIR 白名单；若 A 类但空白名单，则回退规则白名单 |

如果 LLM 未调用工具、参数错误或超过轮数，会回退到规则诊断，不阻断主流程。

---

## 4. 当前覆盖与不足

### 已覆盖

| 模块 | 当前覆盖点 |
| --- | --- |
| DSL | 稳态/瞬态、2D/3D、单材料、多材料、常数/高斯热源、Dirichlet/Neumann/Convection、builtin/gmsh |
| 硬校验 | 类型、值域、维度、后端、region tiling、边界适定性、瞬态必填、高斯热源约束 |
| SANITY_CHECK | 网格各向异性检查、弱 solver 风险检查、高斯热源网格分辨率检查、材料参数量程检查 (R1)、瞬态时间步精度/Fourier 数检查 (R2)、移动热源步长检查 (R3)、内嵌小块分辨率检查 (R4)，带自动 resolution/solver/dt 建议 |
| PHYS_CHECK | 收敛、非有限值、无源导热最大值原理、温度爆炸 |
| DIAGNOSE | compile error、timeout、crash、not_converged、nan、out_of_bounds |
| REPAIR | 白名单路径补丁、schema 重校验、用户确认、修复后重新进入 sanity/run |

### 仍偏少或待扩展

| 模块 | 缺口 |
| --- | --- |
| SANITY_CHECK | 缺少 Biot 数（对流边界）等检查（材料参数量程 R1、时间步精度/Fourier 数 R2、移动热源步长 R3、内嵌小块分辨率 R4 已补） |
| DIAGNOSE | crash 目前较粗，只映射到边界和 solver，尚未细分 gmsh 读网格失败、attribute 不匹配、内存/文件缺失等 |
| PHYS_CHECK | 尚未做能量守恒、边界通量平衡、热源功率积分、瞬态单调性/稳态极限等热仿真专用检查 |
| REPAIR | 当前修复依赖 LLM；规则侧没有直接 deterministic patch 策略 |
| RAG | 知识库检索骨架已有，但尚未完全接入 `RAG_PARSE/RAG_SANITY/RAG_FAILURE` 节点 |
