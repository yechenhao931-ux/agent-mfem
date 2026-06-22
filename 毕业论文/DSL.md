# 稳态热 DSL 规范 (v1)

DSL 是 Agent 与 C++ 模板之间的契约,也是逐字段修复的对象。设计三原则:

1. **物理而非 MFEM 内部**:边界用命名面 (left/right/...),不暴露 MFEM 的数字 attribute。
2. **分层**:`problem / domain / physics / numerics / output`,为后续瞬态/耦合预留扩展位。
3. **自校验**:类型、值域、维度一致性、面合法性、适定性全部在 schema 内强制。

实现:`agent_mfem/dsl/`(`schema.py` 校验 · `render.py` 渲染 · `faces.py` 面映射)。

---

## 1. 顶层结构

```yaml
problem:   { type: steady_heat }       # v1 仅 steady_heat
domain:    { ... }                     # 几何 + 网格
physics:   { material, source, boundary }
numerics:  { fem, solver }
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
| `mesh.resolution` | 长度=dim,每项 ≥ 1 | 每轴单元数 |
| `mesh.refine` | ≥ 0,默认 0 | 均匀加密次数 (每次 ×2^dim) |

## 3. physics

### 3.1 material / source
- `material.conductivity` k > 0,W/(m·K)
- `source.value` f,W/m³,默认 0 (无体热源)

### 3.2 boundary — 命名面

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
 \;+\; \sum_{\text{Robin}}\oint_{\Gamma} h\,T_\infty\,w$$

对应 MFEM:`DiffusionIntegrator(k)` · `BoundaryMassIntegrator(h)` · `DomainLFIntegrator(f)` ·
`BoundaryLFIntegrator(−q)` / `BoundaryLFIntegrator(h·T∞)`;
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
```

```python
from agent_mfem.dsl import SteadyHeatDSL, render
dsl = SteadyHeatDSL.from_dict(data)   # 校验,非法即抛 ValidationError
res = render(dsl)                      # res.code, res.field_map
```

示例见 `examples/`:`steady_heat_2d` · `steady_heat_convection_2d` (Robin) · `steady_heat_3d`。
三者均已通过 MFEM 4.8 编译 + 运行 (CG 收敛、无 NaN) 验证。
