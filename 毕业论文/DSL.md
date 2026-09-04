# 热传导 DSL 规范

DSL 是 Agent 与 C++ 模板之间的契约,也是逐字段修复的对象。设计三原则:

1. **物理而非 MFEM 内部**:边界用命名面 (left/right/...),不暴露 MFEM 的数字 attribute。
2. **分层**:`problem / domain / physics / numerics / output`,为后续瞬态/耦合预留扩展位。
3. **自校验**:类型、值域、维度一致性、面合法性、适定性全部在 schema 内强制。

实现:`agent_mfem/dsl/`(`schema.py` 校验 · `render.py` 渲染 · `faces.py` 面映射)。

---

## 1. 顶层结构

```yaml
problem:   { type: steady_heat }       # steady_heat | transient_heat
domain:    { ... }                     # 几何 + 网格
physics:   { material, source, surface_sources, boundary }
numerics:  { fem, solver, time }
output:    { vtk_file }
```

## 2. domain — 几何与网格

| 字段 | 类型 / 值域 | 说明 |
| --- | --- | --- |
| `dim` | 2 \| 3 | 维度 |
| `shape` | rectangle(2D) \| box(3D) | 几何体 |
| `size` | [Lx,Ly] / [Lx,Ly,Lz],全 > 0 | 区域尺寸 |
| `origin` | 长度=dim,默认全 0 | 下角点 (非零时模板生成顶点平移) |
| `mesh.element` | quad\|tri (2D) · hex\|tet (3D) | 单元类型 |
| `mesh.resolution` | 长度=dim,每项 ≥ 1 | 每轴单元数 (gmsh 后端作密度提示→特征长度) |
| `mesh.refine` | ≥ 0,默认 0 | 均匀加密次数 (每次 ×2^dim) |
| `mesh.backend` | builtin(默认) \| gmsh | builtin=MFEM Cartesian (单材料);gmsh=外部网格 (多材料/分区热源必需) |
| `mesh.geometry` | generate(默认) \| file | gmsh 专用:由 regions 生成 .geo,或网格用户自带文件 |
| `mesh.geo_file` | 路径 | gmsh+file:用户 .geo(由 gmsh 网格化) 或 .msh(直接读取) |
| `mesh.msh_file` | 路径,默认 mesh.msh | gmsh:生成 C++ 加载的 .msh 路径 |

## 3. physics

### 3.1 material / source (单材料,builtin 后端)
- `material.conductivity` k > 0,W/(m·K)
- `source.value` f,W/m³,默认 0 (无体热源)

> 多材料时 `material`/`source` 不填,改用 `regions`(见 3.3)。

### 3.2 surface_sources — 三维局部狭缝面热流

`physics.surface_sources` 是可叠加列表，独立于 `boundary`：同一顶面可以同时承受扫描
曝光热流和对流散热。当前元素 `type=slit` 表示三维外表面上的有限矩形狭缝：

| 字段 | 说明 |
| --- | --- |
| `face` | 三维命名面；掩模薄板通常为 `top` |
| `peak_flux` | 进入固体的正吸收热流，W/m² |
| `length` / `width` | 狭缝长轴和短轴全尺寸，m |
| `angle_deg` | 长轴相对面内第一坐标轴的角度 |
| `edge_smoothing` | 可选 tanh 边缘过渡长度；0 为理想硬边缘 |
| `center` | t=0 的面内绝对坐标 `[u,v]` |
| `velocity` | 面内恒定扫描速度 `[vu,vv]`，m/s |
| `active_time` | 可选曝光窗口 `[t_start,t_end]`，窗口外热流为 0 |

面内坐标顺序：`top/bottom=[x,y]`、`left/right=[y,z]`、
`front/back=[x,z]`。移动或带曝光窗口的狭缝必须使用 `transient_heat`；不能与同面的
Dirichlet 边界并用，但可与 Neumann/绝热或 convection 叠加。渲染器用
`BoundaryLFIntegrator(q_abs)` 装配，瞬态时每步 `SetTime` 后重新装配边界载荷。

### 3.3 regions — 多材料 / 分区热源 (gmsh 后端)

`physics.regions` 是材料块列表,**非空即切到 gmsh 后端**,取代全局 `material`/`source`。
每块在列表中的 1-based 次序即其 MFEM **element attribute**;模板用 `PWConstCoefficient`
(按属性取值) 装配分区 k 和分区热源。

| 字段 | 说明 |
| --- | --- |
| `name` | 块名,成为 gmsh 物理组名 (如 steel/chip) |
| `box` | `geometry=generate` 必填:轴对齐范围 (绝对坐标,米) 2D `[x0,y0,x1,y1]` / 3D `[x0,y0,z0,x1,y1,z1]` |
| `conductivity` | 该块 k > 0 |
| `source` | 该块体热源 f,默认 0 |

**生成几何 (`generate`)**:各 `box` 须**轴对齐拼满整个区域且互不重叠** (上下分层、并排分块)。
`tiling.py` 沿所有块边切出共形网格 (共享点/线),`geo.py` 输出 `.geo`,每块一个
`Physical Surface(name, i)` → attr i,每条命名面 `Physical Curve(face, t)` → 边界 attr
(t 沿用 `faces.FACE_ATTR`,与 builtin 一致,故 BC 代码两后端通用)。**目前 generate 仅支持 2D**;
3D 多材料请走 `file` 自带网格。

**自带网格 (`file`)**:`mesh.geo_file` 指向 `.geo`(gmsh 网格化) 或 `.msh`(直接读),
仍用 `regions`(可省 `box`) 按 `name` 绑定各块 k/源。

> ⚠ MFEM 4.8 只认 **MSH 2.2 ASCII**,`mesh_build.py` 调 gmsh 固定 `-format msh22`
> (gmsh 4.x 默认 msh4.1 会被 MFEM 误读)。gmsh 路径:`$GMSH_BIN` 或 `/Applications/Gmsh.app/...`。

### 3.4 boundary — 命名面

键为面名,值为 BC。**省略的面默认绝热** (`neumann flux=0`)。

| 维度 | 合法面名 → MFEM attr |
| --- | --- |
| 2D | left=4(x=0) · right=2(x=Lx) · bottom=1(y=0) · top=3(y=Ly) |
| 3D | left=5(x=0) · right=3(x=Lx) · front=2(y=0) · back=4(y=Ly) · bottom=1(z=0) · top=6(z=Lz) |

> attr 编号取自 MFEM `Make2D/Make3D`,模板内部 (`faces.py`) 负责映射,DSL 不出现数字。

三类 BC (`type` 鉴别):

| type | 字段 | 物理 | 弱形式贡献 |
| --- | --- | --- | --- |
| `dirichlet` | `temperature` T_b | 固定温度 | 本质边界 (ess_bdr + 投影) |
| `neumann` | `flux` q (默认 0) | 外向热流 −k∂T/∂n = q | RHS −∮ q w dS |
| `convection` | `h`>0, `t_inf` | 对流 −k∂T/∂n = h(T−T∞) | LHS +∮ h T w dS,RHS +∮ h T∞ w dS |

**适定性约束**:至少一个 `dirichlet` 或 `convection`,否则纯 Neumann 矩阵奇异 → 校验报错。

## 4. numerics

- `fem.order` H1 阶数,≥ 1,默认 1
- `solver.type` cg\|gmres\|bicgstab (默认 cg;稳态热 SPD 推荐 cg)
- `solver.preconditioner` none\|jacobi (默认 jacobi)
- `solver.tol` > 0 (默认 1e-8) · `solver.max_iter` > 0 (默认 1000)

## 5. output
- `output.name` ParaView 集合名 (默认 `solution`)。模板用 `ParaViewDataCollection` +
  `SetDataFormat(VTKFormat::ASCII)` 输出,产出 `<name>/<name>.pvd` 与 `Cycle000000/*.vtu`
  (ASCII 明文),在 ParaView 中直接打开 `.pvd` 即可。

---

## 6. 弱形式 (模板写死的领域知识)

$$\int_\Omega k\,\nabla T\cdot\nabla w \;+\; \sum_{\text{Robin}}\oint_{\Gamma} h\,T\,w
 \;=\; \int_\Omega f\,w \;-\; \sum_{\text{Neumann}}\oint_{\Gamma} q\,w
 \;+\; \sum_{\text{surface source}}\oint_{\Gamma} q_{abs}\,w
 \;+\; \sum_{\text{Robin}}\oint_{\Gamma} h\,T_\infty\,w$$

对应 MFEM:`DiffusionIntegrator(k)` · `BoundaryMassIntegrator(h)` · `DomainLFIntegrator(f)` ·
`BoundaryLFIntegrator(−q)` / `BoundaryLFIntegrator(q_abs)` /
`BoundaryLFIntegrator(h·T∞)`;
输出 `ParaViewDataCollection` + `VTKFormat::ASCII`。

## 7. field_map (错误反向定位的依据)

`render()` 在产出 C++ 的同时产出 `field_map: {dsl_path: [(line_start,line_end)]}`,
记录每个字段影响的 C++ 行区间。编译错误行号 → 反查 field_map → 受疑 DSL 字段,
是逐字段修复的入口 (详见 FLOW.md §5)。

## 8. 用法

DSL 用 **JSON** 编写。

```bash
python -m agent_mfem.dsl examples/steady_heat_2d.json out.cpp
# 产出 out.cpp 与 out.normalized.json(填满默认值的规范形)
# gmsh 后端时会额外在 out.cpp 同目录生成 .msh(CLI 自动调 build_mesh)
```

```python
from agent_mfem.dsl import HeatDSL, render, build_mesh
dsl = HeatDSL.from_dict(data)   # 校验,非法即抛 ValidationError
res = render(dsl)                      # res.code, res.field_map
if dsl.domain.mesh.backend == "gmsh":
    build_mesh(dsl, out_dir)           # 写 .geo + 调 gmsh → .msh(供 cpp 加载)
```

示例见 `examples/`:`steady_heat_2d` · `steady_heat_convection_2d` (Robin) · `steady_heat_3d`
· `steady_heat_multimat_2d` (gmsh 双材料+分区热源) · `moving_slit_surface_3d`
(三维薄板顶面扫描狭缝)。均已通过 MFEM 4.8 编译 + 运行
(CG 收敛、无 NaN;多材料案例属性正确、全 quad、温度有界) 验证。
