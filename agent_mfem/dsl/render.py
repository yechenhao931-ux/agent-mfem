"""Render a validated heat DSL into MFEM C++ source (steady or transient).

`render()` dispatches on problem.type: `_render_steady` (mirrors MFEM ex1) or
`_render_transient` (ρc ∂T/∂t = ∇·(k∇T)+f, Backward Euler, mirrors ex16).

Strategy: pure Python line composition (no template engine), generalized for:
- 2D rectangle / 3D box Cartesian meshes (optional origin shift, refinement)
- Named-face boundaries → MFEM attributes (see `faces.py`)
- Dirichlet / Neumann / convection (Robin) BCs
- Constant, per-region constant, or formula body sources and conductivity
- Additive rectangular slit heat fluxes on 3D boundary faces
- CG / GMRES / BiCGSTAB + jacobi/none preconditioner

Boundary integrators store pointers to their marker Array + Coefficient, so both
are emitted at C++ function scope (never per-face block scopes) to outlive Assemble.

Weak form  ∫ k∇T·∇w dx  (+ ∮ h T w dS on Robin faces)
         = ∫ f w dx  −  ∮ q w dS (Neumann)  +  ∮ q_abs w dS (surface source)
           + ∮ h T_inf w dS (Robin)

Sign conventions (q, h, T_inf as prescribed in the DSL):
- Neumann `flux` q is the *outward* heat flux, −k ∂T/∂n = q  → RHS −∮ q w dS.
- Surface-source `peak_flux` q_abs is positive *into* the solid → RHS +∮ q_abs w dS.
- Convection: −k ∂T/∂n = h (T − T_inf)  → LHS +∮ h T w dS, RHS +∮ h T_inf w dS.

Alongside the C++ the renderer emits a `field_map`:
    {dsl_path: [(line_start, line_end), ...]}   (1-based, inclusive)
recording the C++ lines each DSL field produced — the hook the error-locator
uses to map a compile error line back to a field.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from agent_mfem.dsl.faces import FACE_ATTR, FACE_LOC, FACE_TANGENT_AXES, FACES_BY_DIM
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.schema import (
    ConstantSource,
    ConvectionBC,
    DirichletBC,
    GaussianSource,
    NeumannBC,
    HeatDSL,
    SlitSurfaceSource,
    TimeExpression,
)


# Auto frame budget: when output.save_every is None, aim for ~this many saved frames
# regardless of step count (few steps → every step; many steps → coarser interval).
_TARGET_SAVE_FRAMES = 200
MAX_TEMPORAL_TRACE_BYTES = 128 * 1024**2


def _effective_save_every(dsl: HeatDSL) -> int:
    """Steps between saved ParaView frames for a transient run.

    An explicit ``output.save_every`` is honored; ``None`` auto-picks an interval so about
    ``_TARGET_SAVE_FRAMES`` real frames are written — the viewer decimates from there.
    """
    configured = dsl.output.save_every
    if configured is not None:
        return configured
    time = dsl.numerics.time
    if time is None:  # not a transient run; unused, but stay defensive
        return 1
    nsteps = int(time.t_end / time.dt + 0.5)
    return max(1, round(nsteps / _TARGET_SAVE_FRAMES))

_ELEMENT = {
    "quad": "Element::QUADRILATERAL",
    "tri": "Element::TRIANGLE",
    "hex": "Element::HEXAHEDRON",
    "tet": "Element::TETRAHEDRON",
}

_SOLVER_CLASS = {
    "cg": "CGSolver",
    "gmres": "GMRESSolver",
    "bicgstab": "BiCGSTABSolver",
}


def _f(x: float) -> str:
    """Format a float as the C++ expects (1.0, 100.0, 1e-08)."""
    return repr(float(x))


def _time_value_cpp(value) -> str:
    return value.to_cpp() if isinstance(value,TimeExpression) else _f(value)


def _boundary_coefficient(name,expression,dynamic):
    if dynamic:
        return (f'   FunctionCoefficient {name}([&](const Vector &) {{ '
                f'const double t = boundary_time; return {expression}; }});')
    return f'   ConstantCoefficient {name}({expression});'


def _is_moving(src) -> bool:
    """A gaussian source is time-dependent iff it drifts (nonzero velocity) or follows a path."""
    if not isinstance(src, GaussianSource):
        return False
    if src.path is not None:
        return True
    return src.velocity is not None and any(v != 0.0 for v in src.velocity)


def _gaussian_path_lines(src, dim: int) -> list[str]:
    """A gaussian whose center follows a custom piecewise-linear path of waypoints.

    Emits a time-dependent FunctionCoefficient that linearly interpolates the center
    between waypoints (clamped to the endpoints outside [t0, tN])."""
    wps = src.path
    n = len(wps)
    ts = ", ".join(_f(w.t) for w in wps)
    cs = ", ".join("{" + ", ".join(_f(w.point[k]) for w in wps) + "}" for k in range(dim))
    return [
        "   FunctionCoefficient f_coef([](const Vector &x, double t) -> double {   // gaussian on a custom path, W/m^3",
        f"      const int N = {n};",
        f"      const double ts[{n}] = {{{ts}}};",
        f"      const double cs[{dim}][{n}] = {{{cs}}};   // cs[axis][waypoint]",
        f"      double xc[{dim}];",
        f"      if (t <= ts[0]) {{ for (int k = 0; k < {dim}; ++k) xc[k] = cs[k][0]; }}",
        f"      else if (t >= ts[N-1]) {{ for (int k = 0; k < {dim}; ++k) xc[k] = cs[k][N-1]; }}",
        "      else {",
        "         int i = 0; while (i < N - 1 && t > ts[i+1]) ++i;",
        "         double a = (t - ts[i]) / (ts[i+1] - ts[i]);",
        f"         for (int k = 0; k < {dim}; ++k) xc[k] = cs[k][i] + a * (cs[k][i+1] - cs[k][i]);",
        "      }",
        "      double r2 = 0.0, dxi;",
        f"      for (int k = 0; k < {dim}; ++k) {{ dxi = x(k) - xc[k]; r2 += dxi * dxi; }}",
        f"      return {_f(src.amplitude)} * exp(-r2 / (2.0 * {_f(src.sigma)} * {_f(src.sigma)}));",
        "   });",
    ]


def _field_coefficient(name: str, expression: FieldExpression | PiecewiseExpression) -> str:
    signature = "const Vector &position, double t" if expression.uses_time else "const Vector &position"
    return f"   FunctionCoefficient {name}([]({signature}) -> double {{ return {expression.to_cpp()}; }});"


def _scalar_coefficient(name: str, value: float | FieldExpression) -> str:
    if isinstance(value, FieldExpression):
        return _field_coefficient(name, value)
    return f"   ConstantCoefficient {name}({_f(value)});"


def _dirichlet_projection(spec: DirichletBC, attribute: int, grid_function: str) -> str:
    value = spec.temperature
    if isinstance(value, (FieldExpression, PiecewiseExpression)):
        coefficient = _field_coefficient("v", value).strip()
        if value.uses_time:
            coefficient += " v.SetTime(t);"
    else:
        coefficient = f"ConstantCoefficient v({_time_value_cpp(value)});"
    return (
        f"   {{ Array<int> mk(mesh.bdr_attributes.Max()); mk = 0; mk[{attribute} - 1] = 1; "
        f"{coefficient} {grid_function}.ProjectBdrCoefficient(v, mk); }}"
    )


def _source_coef_lines(src, dim: int) -> list[str]:
    """C++ lines declaring `f_coef` for the global (builtin-backend) body source.

    A constant source uses ConstantCoefficient. Formulas and Gaussian hotspots
    use FunctionCoefficient, with a time argument for dynamic loads."""
    if isinstance(src, ConstantSource):
        return [f"   ConstantCoefficient f_coef({_f(src.value)});"]
    if isinstance(src, (FieldExpression, PiecewiseExpression)):
        return [_field_coefficient("f_coef", src)]
    if src.path is not None:
        return _gaussian_path_lines(src, dim)
    moving = _is_moving(src)
    sig = "const Vector &x, double t" if moving else "const Vector &x"
    lines = [
        f"   FunctionCoefficient f_coef([]({sig}) -> double {{   // gaussian body source, W/m^3",
        "      double r2 = 0.0, dxi;",
    ]
    for i in range(dim):
        ci = f"({_f(src.center[i])} + {_f(src.velocity[i])} * t)" if moving else _f(src.center[i])
        lines.append(f"      dxi = x({i}) - {ci}; r2 += dxi * dxi;")
    lines.append(
        f"      return {_f(src.amplitude)} * exp(-r2 / (2.0 * {_f(src.sigma)} * {_f(src.sigma)}));"
    )
    lines.append("   });")
    return lines


def _is_time_dependent_slit(src: SlitSurfaceSource) -> bool:
    """A slit load changes in time when it moves or has an on/off window."""
    return any(v != 0.0 for v in src.velocity) or src.active_time is not None


def _slit_surface_coef_lines(src: SlitSurfaceSource, index: int) -> list[str]:
    """Emit a rectangular absorbed-flux coefficient in a face-local coordinate plane."""
    axes = FACE_TANGENT_AXES[3][src.face]
    dynamic = _is_time_dependent_slit(src)
    sig = "const Vector &x, double t" if dynamic else "const Vector &x"
    name = f"qslit_{index}"
    lines = [
        f"   FunctionCoefficient {name}([]({sig}) -> double {{   // absorbed slit flux into solid, W/m^2",
    ]
    if src.active_time is not None:
        lines.append(
            f"      if (t < {_f(src.active_time[0])} || t > {_f(src.active_time[1])}) return 0.0;"
        )
    centers = []
    for i in range(2):
        if dynamic and src.velocity[i] != 0.0:
            centers.append(f"({_f(src.center[i])} + {_f(src.velocity[i])} * t)")
        else:
            centers.append(_f(src.center[i]))
    lines += [
        f"      const double du = x({axes[0]}) - {centers[0]};",
        f"      const double dv = x({axes[1]}) - {centers[1]};",
        f"      const double theta = {_f(src.angle_deg)} * 0.017453292519943295;",
        "      const double ct = cos(theta), st = sin(theta);",
        "      const double xi = ct * du + st * dv;       // slit major axis",
        "      const double eta = -st * du + ct * dv;     // slit minor axis",
    ]
    if src.edge_smoothing > 0.0:
        eps = _f(src.edge_smoothing)
        lines += [
            f"      const double wx = 0.5 * (tanh((xi + {_f(src.length / 2.0)}) / {eps})",
            f"                              - tanh((xi - {_f(src.length / 2.0)}) / {eps}));",
            f"      const double wy = 0.5 * (tanh((eta + {_f(src.width / 2.0)}) / {eps})",
            f"                              - tanh((eta - {_f(src.width / 2.0)}) / {eps}));",
            f"      return {_f(src.peak_flux)} * wx * wy;",
        ]
    else:
        lines += [
            f"      return (fabs(xi) <= {_f(src.length / 2.0)} && fabs(eta) <= {_f(src.width / 2.0)})",
            f"             ? {_f(src.peak_flux)} : 0.0;",
        ]
    lines.append("   });")
    return lines


@dataclass
class RenderResult:
    code: str
    field_map: dict[str, list[tuple[int, int]]]
    backend: str = "cpu"


_METAL_UMA_RECOMPUTE_ROOT = Path(__file__).resolve().parent.parent.parent.parent / "mfem-uma-recompute-metal"
_AUTO_METAL_UMA_MIN_DOFS = 20000


def _estimated_hex_dofs(dsl: HeatDSL) -> int:
    n = dsl.domain.mesh.resolution
    scale = 2 ** dsl.domain.mesh.refine
    p = dsl.numerics.fem.order
    return (n[0] * scale * p + 1) * (n[1] * scale * p + 1) * (n[2] * scale * p + 1)


def uses_metal_uma(dsl: HeatDSL) -> bool:
    """Whether this validated DSL should render to the fused Metal UMA operator path."""
    req = os.environ.get("AGENT_MFEM_BACKEND", dsl.numerics.solver.backend)
    if req not in ("metal_uma", "auto"):
        return False
    if dsl.problem.type != "steady_heat":
        return False
    if dsl.domain.dim != 3 or dsl.domain.mesh.element != "hex" or dsl.domain.mesh.backend != "builtin":
        return False
    if dsl.numerics.fem.order not in (2, 4):
        return False
    if dsl.numerics.solver.type != "cg":
        return False
    if isinstance(dsl.physics.material.conductivity, FieldExpression):
        return False
    if any(isinstance(v, DirichletBC) and isinstance(v.temperature, FieldExpression)
           for v in dsl.physics.boundary.values()):
        return False
    if any(isinstance(v, ConvectionBC) for v in dsl.physics.boundary.values()):
        return False
    if req == "auto" and _estimated_hex_dofs(dsl) < _AUTO_METAL_UMA_MIN_DOFS:
        return False
    return True


class _Builder:
    """Append C++ lines, optionally tagging each block with its DSL field path."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.field_map: dict[str, list[tuple[int, int]]] = {}

    def add(self, *lines: str, field: str | None = None) -> None:
        start = len(self.lines) + 1
        self.lines.extend(lines)
        if field is not None:
            self.field_map.setdefault(field, []).append((start, len(self.lines)))

    def blank(self) -> None:
        self.lines.append("")

    def result(self, backend: str = "cpu") -> RenderResult:
        return RenderResult("\n".join(self.lines) + "\n", self.field_map, backend=backend)


def _verification_lines(exact_cpp: str) -> list[str]:
    """C++ measuring the discrete solution against a closed-form one.

    No integration rule is passed: `ComputeLpError` then defaults to order 2p+3
    (`fem/gridfunc.cpp`), which is *higher* than the 2p+1 `ex5.cpp` sets explicitly.
    Under-integrating the error integral is the classic way to get a convergence
    rate that looks textbook-perfect and is wrong, so take the safer default.

    Only the raw norms are emitted. Normalization happens in Python, so changing
    the error's denominator never costs an MFEM re-run.
    """
    return [
        "   // ---------- Verification against the closed-form solution ----------",
        "   FunctionCoefficient u_exact([](const Vector &x) -> double {",
        f"      {exact_cpp}",
        "   });",
        "   const double l2_err  = T.ComputeL2Error(u_exact);",
        "   const double max_err = T.ComputeMaxError(u_exact);",
    ]


_VERIFY_DIAG_LINES = (
    '        << ", \\"l2_error\\": "  << l2_err',
    '        << ", \\"max_error\\": " << max_err',
)


def _dump_lines(name: str, *, time_expr: str | None = None) -> list[str]:
    """Write the mesh and the solved GridFunction in MFEM's own text formats.

    The ParaView output duplicates nodes per cell and prints at the stream's
    default 6 digits, so it cannot support a node-by-node comparison. `.mesh` +
    `.gf` at precision 17 are lossless and share a parser with any other MFEM
    program's output — which is what lets a harness diff this solution against a
    reference code's, degree of freedom by degree of freedom.

    A `<name>.meta` sidecar records the physical time the field represents so the
    comparator can refuse to score two runs at different times. Steady runs carry
    no time; `time_expr` is the C++ expression for a transient run's final time
    (its `t_final` variable), written so a t=1.0 field is never silently compared
    against a t=2.0 one.
    """
    lines = [
        "   // ---------- Raw solution dump (verification harnesses) ----------",
        f'   mesh.Save("{name}.mesh", 17);',
        f'   T.Save("{name}.gf", 17);',
    ]
    if time_expr is None:
        lines.append(f'   {{ ofstream meta("{name}.meta"); meta << "problem=steady_heat\\n"; }}')
    else:
        lines.append(
            f'   {{ ofstream meta("{name}.meta"); meta << "problem=transient_heat\\n"'
            f' << "t_end=" << {time_expr} << "\\n"; }}'
        )
    return lines


def render(
    dsl: HeatDSL, *, exact: str | None = None, dump_solution: bool = False,
    estimate_error: bool = False, max_dofs: int | None = None, temporal_trace: bool = False,
) -> RenderResult:
    """Render a validated heat DSL to MFEM C++ + field_map.

    Dispatches on problem.type: 'steady_heat' (default) or 'transient_heat'.

    `exact` is a C++ return statement for the closed-form T(x); `dump_solution`
    additionally writes `<output.name>.mesh` / `.gf`. Both are *renderer* arguments
    rather than DSL fields on purpose: verification plumbing — above all the
    reference solution — must stay outside anything the repair loop can rewrite,
    so the agent cannot edit its own answer key. Both default off, and with both
    off the generated code is unchanged.
    """
    if dsl.problem.type == "transient_heat":
        if exact is not None:
            raise NotImplementedError(
                "exact= is only wired for steady_heat; the transient path needs the "
                "closed-form solution evaluated at the final step, nsteps*dt"
            )
        return _render_transient(dsl, dump_solution=dump_solution,
                                 estimate_error=estimate_error, max_dofs=max_dofs, temporal_trace=temporal_trace)
    return _render_steady(dsl, exact=exact, dump_solution=dump_solution,
                          estimate_error=estimate_error, max_dofs=max_dofs)


def _zz_lines(order: int) -> list[str]:
    """MFEM ZZ recovered-gradient indicator, weighted by scalar conductivity.

    Keep with_coeff=false: DiffusionIntegrator.ComputeFluxEnergy already weights
    by k. Multiplying gradients by k again would give the wrong energy scaling.
    No exact solution, reference field, or additional PDE solve is used.
    """
    return [
        '   ostringstream zz_json; zz_json << setprecision(17);',
        '   double zz_relative = -1.0;',
        '   if (!solver.GetConverged() || T.CheckFinite()) {',
        '      zz_json << "{\\"status\\":\\"invalid_solution\\"}";',
        '   } else {',
        f'      H1_FECollection flux_fec({order}, dim);',
        '      FiniteElementSpace flux_space(&mesh, &flux_fec, dim);',
        '      DiffusionIntegrator zz_integrator(k_coef);',
        '      ZienkiewiczZhuEstimator zz(zz_integrator, T, flux_space);',
        '      zz.SetWithCoeff(false);',
        '      zz.SetFluxAveraging(1);',
        '      const Vector &local_errors = zz.GetLocalErrors();',
        '      const double eta = zz.GetTotalError();',
        '      double energy = 0.0;',
        '      Vector grad(dim);',
        '      vector<pair<double, int> > hotspots;',
        '      for (int e = 0; e < mesh.GetNE(); ++e) {',
        '         hotspots.push_back(make_pair(local_errors[e], e));',
        '         ElementTransformation *tr = mesh.GetElementTransformation(e);',
        f'         const IntegrationRule &ir = IntRules.Get(mesh.GetElementBaseGeometry(e), {2 * order + 2});',
        '         for (int j = 0; j < ir.GetNPoints(); ++j) {',
        '            const IntegrationPoint &ip = ir.IntPoint(j);',
        '            tr->SetIntPoint(&ip); T.GetGradient(*tr, grad);',
        '            energy += ip.weight * tr->Weight() * k_coef.Eval(*tr, ip) * (grad * grad);',
        '         }',
        '      }',
        '      if (!isfinite(eta) || !isfinite(energy) || eta < 0 || energy < 0 || local_errors.CheckFinite()) {',
        '         zz_json << "{\\"status\\":\\"invalid_estimate\\"}";',
        '      } else if (sqrt(energy) <= 1e-12 && eta > 0) {',
        '         zz_json << "{\\"status\\":\\"indeterminate_scale\\"}";',
        '      } else {',
        '         zz_relative = energy > 0 ? eta / sqrt(energy) : 0.0;',
        '         sort(hotspots.rbegin(), hotspots.rend());',
        '         zz_json << "{\\"status\\":\\"ok\\",\\"estimator\\":\\"ZZ_gradient_energy\\""',
        '                 << ",\\"interface_averaging\\":\\"within_material_attribute\\""',
        '                 << ",\\"error_estimate\\":" << eta',
        '                 << ",\\"energy_norm\\":" << sqrt(energy)',
        '                 << ",\\"hotspots\\":[";',
        '         for (int i = 0; i < min(5, (int)hotspots.size()); ++i) {',
        '            if (i) { zz_json << ","; }',
        '            zz_json << "{\\"element\\":" << hotspots[i].second',
        '                    << ",\\"indicator\\":" << hotspots[i].first << "}";',
        '         }',
        '         zz_json << "]}";',
        '      }',
        '   }',
    ]


def _render_steady_metal_uma(
    dsl: HeatDSL, *, exact: str | None = None, dump_solution: bool = False,
    estimate_error: bool = False, max_dofs: int | None = None,
) -> RenderResult:
    """Render a 3D hex steady-heat DSL (p=2 D=3,Q=4 or p=4 D=5,Q=5) to the fused Metal UMA path."""
    dom = dsl.domain
    dim = 3
    order = dsl.numerics.fem.order
    faces = FACES_BY_DIM[dim]
    attr = FACE_ATTR[dim]
    loc = FACE_LOC[dim]
    bc = dsl.physics.boundary
    surface_sources = dsl.physics.surface_sources
    is_p4 = (order == 4)
    op_header = '"uma_fused_operator.hpp"' if is_p4 else '"uma_fused_operator34.hpp"'
    op_class = "UMAFusedDiffusion55Operator" if is_p4 else "UMAFusedDiffusion34Operator"
    shader_file = Path(os.getenv("MFEM_UMA_RECOMPUTE_DIR", _METAL_UMA_RECOMPUTE_ROOT)) / "shaders" / (
        "uma_fused_diffusion55.metal" if is_p4 else "uma_fused_diffusion34.metal"
    )
    gmode_name = dsl.numerics.solver.geometry_mode
    k_val = dsl.physics.material.conductivity
    cg_tol = dsl.numerics.solver.tol
    cg_max_iter = dsl.numerics.solver.max_iter
    b = _Builder()

    header = [
        f"// generated by agent-mfem DSL v1 (steady heat, Metal UMA fused p={order}) — DO NOT EDIT MANUALLY",
        '#include "mfem.hpp"',
        f"#include {op_header}",
        "#include <chrono>",
        "#include <cmath>",
        "#include <cstdlib>",
        "#include <fstream>",
        "#include <iostream>",
    ]
    if estimate_error:
        header += ['#include <sstream>', '#include <iomanip>', '#include <algorithm>',
                   '#include <vector>', '#include <utility>']
    header += [
        "",
        "using namespace std;",
        "using namespace mfem;",
        "using namespace mfem_uma_recompute;",
        "",
        "class ScaledMetalOperator : public Operator {",
        "   const Operator &op_;",
        "   const real_t scale_;",
        "public:",
        "   ScaledMetalOperator(const Operator &op, real_t scale) : Operator(op.Height()), op_(op), scale_(scale) {}",
        "   void Mult(const Vector &x, Vector &y) const override { op_.Mult(x, y); y *= scale_; }",
        "   MemoryClass GetMemoryClass() const override { return op_.GetMemoryClass(); }",
        "};",
        "",
        "int main(int /*argc*/, char* /*argv*/[])",
        "{",
        '   setenv("MFEM_METAL_UMA_MODE", "off", 1);',
        '   Device device("metal");',
        "   using Clock = std::chrono::steady_clock;",
        "   auto ms_since = [](Clock::time_point t0) {",
        "      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();",
        "   };",
        "   const auto total_start = Clock::now();",
    ]
    b.add(*header)

    # ---------- Mesh ----------
    b.add("   // ---------- Mesh ----------")
    n = dom.mesh.resolution
    s = dom.size
    b.add(
        f"   Mesh mesh = Mesh::MakeCartesian3D({n[0]}, {n[1]}, {n[2]}, "
        f"Element::HEXAHEDRON, {_f(s[0])}, {_f(s[1])}, {_f(s[2])});",
        field="domain.mesh",
    )
    origin = dom.origin or [0.0, 0.0, 0.0]
    if any(o != 0.0 for o in origin):
        b.add(
            "   for (int i = 0; i < mesh.GetNV(); ++i) {",
            "      real_t *v = mesh.GetVertex(i);",
        )
        for d in range(dim):
            b.add(f"      v[{d}] += real_t({_f(origin[d])});")
        b.add("   }", field="domain.origin")
    if dom.mesh.refine > 0:
        b.add(
            f"   for (int i = 0; i < {dom.mesh.refine}; ++i) {{ mesh.UniformRefinement(); }}",
            field="domain.mesh",
        )
    b.add("   const int dim = mesh.Dimension();")
    b.blank()

    # ---------- FE space (GLL nodal basis required for fused Metal UMA) ----------
    b.add("   // ---------- FE space ----------")
    b.add(f"   H1_FECollection fec({order}, dim, BasisType::GaussLobatto);", field="numerics.fem.order")
    b.add(
        "   FiniteElementSpace fespace(&mesh, &fec);",
        '   cout << "ndofs = " << fespace.GetTrueVSize() << endl;',
    )
    if estimate_error and max_dofs is not None:
        b.add(
            f'   if (fespace.GetTrueVSize() > {int(max_dofs)}) {{',
            '      cout << "===DIAG_BEGIN===\\n{\\"zz_budget_exceeded\\":true,\\"ndofs\\":"',
            '           << fespace.GetTrueVSize() << "}\\n===DIAG_END===" << endl;',
            '      return 0;',
            '   }',
        )
    b.blank()

    dirichlet = [(f, bc[f]) for f in faces if isinstance(bc[f], DirichletBC)]
    neumann = [(f, bc[f]) for f in faces if isinstance(bc[f], NeumannBC)]

    b.add(
        "   // ---------- Essential BCs (Dirichlet) ----------",
        "   Array<int> ess_bdr(mesh.bdr_attributes.Max());",
        "   ess_bdr = 0;",
    )
    for face, _spec in dirichlet:
        b.add(
            f"   ess_bdr[{attr[face]} - 1] = 1;   // {face} ({loc[face]})",
            field=f"physics.boundary.{face}",
        )
    b.add(
        "   Array<int> ess_tdof_list;",
        "   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);",
    )
    b.blank()

    # ---------- Dirichlet lift T_D ----------
    b.add(
        "   // ---------- Solution + Dirichlet lift T_D ----------",
        "   GridFunction T(&fespace);",
        "   T = 0.0;",
    )
    for face, spec in dirichlet:
        b.add(
            f"   {{ Array<int> mk(mesh.bdr_attributes.Max()); mk = 0; mk[{attr[face]} - 1] = 1; "
            f"ConstantCoefficient v({_f(spec.temperature)}); T.ProjectBdrCoefficient(v, mk); }}"
            f"   // {face}",
            field=f"physics.boundary.{face}",
        )
    b.blank()

    active_neumann = [(f, s) for f, s in neumann if s.flux != 0.0]
    if active_neumann or surface_sources:
        b.add("   // ---------- Boundary markers + coefficients ----------")
        for face, spec in active_neumann:
            b.add(
                f"   Array<int> mk_{face}(mesh.bdr_attributes.Max()); mk_{face} = 0; mk_{face}[{attr[face]} - 1] = 1;",
                f"   ConstantCoefficient q_{face}({_f(-spec.flux)});   // {face} Neumann",
                field=f"physics.boundary.{face}",
            )
        for i, src in enumerate(surface_sources):
            b.add(
                f"   Array<int> mk_slit_{i}(mesh.bdr_attributes.Max()); mk_slit_{i} = 0; "
                f"mk_slit_{i}[{attr[src.face]} - 1] = 1;",
                field=f"physics.surface_sources.{i}.face",
            )
            b.add(*_slit_surface_coef_lines(src, i), field=f"physics.surface_sources.{i}")
        b.blank()

    # ---------- RHS ----------
    b.add(
        "   // ---------- RHS ----------",
        "   LinearForm b(&fespace);",
    )
    b.add(*_source_coef_lines(dsl.physics.source, dim), field="physics.source")
    b.add("   b.AddDomainIntegrator(new DomainLFIntegrator(f_coef));")
    for face, spec in neumann:
        if spec.flux == 0.0:
            continue
        b.add(f"   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(q_{face}), mk_{face});   // {face}")
    for i, src in enumerate(surface_sources):
        b.add(
            f"   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(qslit_{i}), mk_slit_{i});",
            field=f"physics.surface_sources.{i}",
        )
    b.add("   b.Assemble();")
    b.blank()

    # ---------- Fused Metal UMA Diffusion Operator ----------
    b.add(
        "   // ---------- Fused Metal UMA Operator (NoCopy + JPDC 2026 Recompute) ----------",
        f"   ConstantCoefficient k_coef({_f(k_val)});",
        "   const auto asm_start = Clock::now();",
    )
    if is_p4:
        b.add(
            "   IntegrationRules gll_rules(0, Quadrature1D::GaussLobatto);",
            "   const IntegrationRule &ir = gll_rules.Get(Geometry::CUBE, 7);",
        )
    else:
        b.add("   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 7);")
    b.add(
        f'   {op_class} fused_op(fespace, ir, ParseGeometryMode("{gmode_name}"), false, "{shader_file}");',
        f"   ScaledMetalOperator scaled_op(fused_op, real_t({_f(k_val)}));",
        "   const double assemble_ms = ms_since(asm_start);",
        field="numerics.solver.backend",
    )
    b.blank()

    # ---------- Non-homogeneous Dirichlet lift: solve A_0 X = b - A T_D, then T = T_D + X ----------
    b.add(
        "   // ---------- Non-homogeneous Dirichlet lift + Matrix-Free CG Solve ----------",
        "   const int ndofs = fespace.GetTrueVSize();",
        "   Vector Td_managed(ndofs, MemoryType::MANAGED);",
        "   Td_managed = T;",
        "   Vector A_Td(ndofs, MemoryType::MANAGED);",
        "   Vector B(ndofs, MemoryType::MANAGED), X(ndofs, MemoryType::MANAGED);",
        "   scaled_op.Mult(Td_managed, A_Td);",
        "   B = b;",
        "   B -= A_Td;",
        "   B.SetSubVector(ess_tdof_list, 0.0);",
        "   X = 0.0;",
        "   ConstrainedOperator system(&scaled_op, ess_tdof_list);",
        "   CGSolver solver;",
        "   solver.SetOperator(system);",
        f"   solver.SetRelTol({_f(cg_tol)});",
        f"   solver.SetMaxIter({cg_max_iter});",
        "   solver.SetPrintLevel(1);",
        "   fused_op.ResetStats();",
        "   const auto solve_start = Clock::now();",
        "   solver.Mult(B, X);",
        "   const double solve_ms = ms_since(solve_start);",
        "   const auto fused_stats = fused_op.GetStats();",
        "   Vector true_residual(ndofs, MemoryType::MANAGED);",
        "   system.Mult(X, true_residual);",
        "   true_residual -= B;",
        "   const double true_residual_l2 = true_residual.Norml2();",
        "   const double rhs_l2 = B.Norml2();",
        "   T += X;",
        "   const double total_ms = ms_since(total_start);",
    )
    b.blank()

    if exact is not None:
        b.add(*_verification_lines(exact))
        b.blank()
    if estimate_error:
        b.add(*_zz_lines(order))
        b.blank()

    b.add("   // ---------- Diagnostics (machine-readable JSON for the agent) ----------")
    b.add(
        '   cout << "===DIAG_BEGIN===" << endl;',
        '   cout.precision(17);',
        '   cout << "{"',
        '        << "\\"converged\\": "      << (solver.GetConverged() ? "true" : "false")',
        '        << ", \\"backend\\": \\"metal_uma\\""',
        '        << ", \\"real_bytes\\": " << sizeof(real_t)',
        f'        << ", \\"operator\\": \\"{op_class}\\""',
        '        << ", \\"effective_geometry_mode\\": \\"" << GeometryModeName(fused_op.EffectiveMode()) << "\\""',
        '        << ", \\"geom_bytes\\": "    << fused_op.GeometricBufferBytes()',
        '        << ", \\"assemble_ms\\": "   << assemble_ms',
        '        << ", \\"solve_ms\\": "      << solve_ms',
        '        << ", \\"gpu_ms\\": "        << fused_stats.gpu_ms',
        '        << ", \\"total_ms\\": "      << total_ms',
        '        << ", \\"nocopy_cache_hits\\": " << fused_stats.nocopy_cache_hits',
        '        << ", \\"nocopy_cache_misses\\": " << fused_stats.nocopy_cache_misses',
        '        << ", \\"iterations\\": "    << solver.GetNumIterations()',
        '        << ", \\"final_residual\\": " << solver.GetFinalNorm()',
        '        << ", \\"initial_residual\\": " << solver.GetInitialNorm()',
        '        << ", \\"true_residual_l2\\": " << true_residual_l2',
        '        << ", \\"rhs_l2\\": " << rhs_l2',
        '        << ", \\"residual_norm\\": \\"l2_unpreconditioned_eliminated_system\\""',
        '        << ", \\"essential_tdofs\\": " << ess_tdof_list.Size()',
        '        << ", \\"ndofs\\": "         << fespace.GetTrueVSize()',
        '        << ", \\"num_elements\\": "  << mesh.GetNE()',
        '        << ", \\"num_materials\\": " << mesh.attributes.Max()',
        '        << ", \\"num_bdr_attr\\": "  << mesh.bdr_attributes.Max()',
        '        << ", \\"nonfinite_nodes\\": " << T.CheckFinite()',
        '        << ", \\"T_min\\": "         << T.Min()',
        '        << ", \\"T_max\\": "         << T.Max()',
        '        << ", \\"T_mean\\": "        << (T.Sum() / T.Size())',
        *(['        << ", \\"zz\\": " << zz_json.str()'] if estimate_error else []),
        *(_VERIFY_DIAG_LINES if exact is not None else ()),
        '        << "}" << endl;',
        '   cout << "===DIAG_END===" << endl;',
    )
    b.blank()

    name = dsl.output.name
    b.add("   // ---------- Output (ParaView, ASCII) ----------")
    b.add(f'   ParaViewDataCollection pvdc("{name}", &mesh);', field="output.name")
    b.add(
        "   pvdc.SetDataFormat(VTKFormat::ASCII);",
        f"   pvdc.SetLevelsOfDetail({order});",
        '   pvdc.RegisterField("temperature", &T);',
        "   pvdc.SetCycle(0);",
        "   pvdc.SetTime(0.0);",
        "   pvdc.Save();",
    )
    b.add(f'   cout << "wrote ParaView collection: " << "{name}" << endl;', field="output.name")
    if dump_solution:
        b.add(*_dump_lines(name))
    b.add("   return 0;", "}")
    return b.result(backend="metal_uma")


def _render_steady(
    dsl: HeatDSL, *, exact: str | None = None, dump_solution: bool = False,
    estimate_error: bool = False, max_dofs: int | None = None,
) -> RenderResult:
    """Render a validated steady-heat DSL to MFEM C++ source + field_map."""
    if uses_metal_uma(dsl):
        return _render_steady_metal_uma(
            dsl, exact=exact, dump_solution=dump_solution,
            estimate_error=estimate_error, max_dofs=max_dofs,
        )
    dom = dsl.domain
    dim = dom.dim
    faces = FACES_BY_DIM[dim]
    attr = FACE_ATTR[dim]
    loc = FACE_LOC[dim]
    bc = dsl.physics.boundary
    variable_body = isinstance(dsl.physics.source, (GaussianSource, FieldExpression))
    material = dsl.physics.material
    variable_k = material is not None and isinstance(material.conductivity, FieldExpression)
    variable_dirichlet = any(isinstance(v, DirichletBC) and isinstance(v.temperature, FieldExpression)
                             for v in bc.values())
    surface_sources = dsl.physics.surface_sources
    b = _Builder()

    # ---------- Header ----------
    header = [
        "// generated by agent-mfem DSL v1 (steady heat) — DO NOT EDIT MANUALLY",
        '#include "mfem.hpp"',
        "#include <chrono>",
        "#include <fstream>",
        "#include <iostream>",
    ]
    if variable_body or variable_k or variable_dirichlet or surface_sources or estimate_error:
        header.append("#include <cmath>")
    if estimate_error:
        header += ['#include <sstream>', '#include <iomanip>', '#include <algorithm>',
                   '#include <vector>', '#include <utility>']
    header += [
        "",
        "using namespace std;",
        "using namespace mfem;",
        "",
        "int main(int /*argc*/, char* /*argv*/[])",
        "{",
    ]
    b.add(*header)

    # ---------- Mesh ----------
    b.add("   // ---------- Mesh ----------")
    if dom.mesh.backend == "gmsh":
        # gmsh backend: load the .msh built by mesh_build (attributes carry the
        # material regions; boundary attributes follow the faces.FACE_ATTR convention).
        msh = dom.mesh.msh_file.rsplit("/", 1)[-1]
        b.add(f'   Mesh mesh("{msh}");', field="domain.mesh")
    else:
        el = _ELEMENT[dom.mesh.element]
        n = dom.mesh.resolution
        s = dom.size
        if dim == 2:
            mesh_line = (
                f"   Mesh mesh = Mesh::MakeCartesian2D({n[0]}, {n[1]}, {el}, "
                f"true, {_f(s[0])}, {_f(s[1])});"
            )
        else:
            mesh_line = (
                f"   Mesh mesh = Mesh::MakeCartesian3D({n[0]}, {n[1]}, {n[2]}, "
                f"{el}, {_f(s[0])}, {_f(s[1])}, {_f(s[2])});"
            )
        b.add(mesh_line, field="domain.mesh")

        origin = dom.origin or [0.0] * dim
        if any(o != 0.0 for o in origin):
            shift = ", ".join(_f(o) for o in origin)
            b.add(f"   // shift origin to ({shift})")
            b.add(
                "   for (int i = 0; i < mesh.GetNV(); ++i) {",
                "      double *v = mesh.GetVertex(i);",
            )
            for d in range(dim):
                b.add(f"      v[{d}] += {_f(origin[d])};")
            b.add("   }", field="domain.origin")

    if dom.mesh.refine > 0:
        b.add(
            f"   for (int i = 0; i < {dom.mesh.refine}; ++i) {{ mesh.UniformRefinement(); }}",
            field="domain.mesh",
        )

    b.add("   const int dim = mesh.Dimension();")
    b.blank()

    # ---------- FE space ----------
    b.add("   // ---------- FE space ----------")
    b.add(f"   H1_FECollection fec({dsl.numerics.fem.order}, dim);", field="numerics.fem.order")
    b.add(
        "   FiniteElementSpace fespace(&mesh, &fec);",
        '   cout << "ndofs = " << fespace.GetTrueVSize() << endl;',
    )
    if estimate_error and max_dofs is not None:
        b.add(
            f'   if (fespace.GetTrueVSize() > {int(max_dofs)}) {{',
            '      cout << "===DIAG_BEGIN===\\n{\\"zz_budget_exceeded\\":true,\\"ndofs\\":"',
            '           << fespace.GetTrueVSize() << "}\\n===DIAG_END===" << endl;',
            '      return 0;',
            '   }',
        )
    b.blank()

    dirichlet = [(f, bc[f]) for f in faces if isinstance(bc[f], DirichletBC)]
    neumann = [(f, bc[f]) for f in faces if isinstance(bc[f], NeumannBC)]
    convection = [(f, bc[f]) for f in faces if isinstance(bc[f], ConvectionBC)]

    # ---------- Essential (Dirichlet) BCs ----------
    b.add(
        "   // ---------- Essential BCs (Dirichlet) ----------",
        "   Array<int> ess_bdr(mesh.bdr_attributes.Max());",
        "   ess_bdr = 0;",
    )
    for face, _spec in dirichlet:
        b.add(
            f"   ess_bdr[{attr[face]} - 1] = 1;   // {face} ({loc[face]})",
            field=f"physics.boundary.{face}",
        )
    b.add(
        "   Array<int> ess_tdof_list;",
        "   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);",
    )
    b.blank()

    # ---------- Solution + Dirichlet projection ----------
    b.add(
        "   // ---------- Solution + Dirichlet projection ----------",
        "   GridFunction T(&fespace);",
        "   T = 0.0;",
    )
    for face, spec in dirichlet:
        b.add(
            _dirichlet_projection(spec, attr[face], "T") + f"   // {face}",
            field=f"physics.boundary.{face}",
        )
    b.blank()

    # ---------- Boundary markers + coefficients (function scope: alive through Assemble) ----------
    # NOTE: markers and coefficients MUST outlive a.Assemble()/b.Assemble() — the
    # integrators store pointers to them, so per-face block scopes would dangle.
    active_neumann = [(f, s) for f, s in neumann if s.flux != 0.0]
    if active_neumann or convection or surface_sources:
        b.add("   // ---------- Boundary markers + coefficients ----------")
        for face, spec in active_neumann:
            b.add(
                f"   Array<int> mk_{face}(mesh.bdr_attributes.Max()); mk_{face} = 0; mk_{face}[{attr[face]} - 1] = 1;",
                f"   ConstantCoefficient q_{face}({_f(-spec.flux)});   // {face} Neumann",
                field=f"physics.boundary.{face}",
            )
        for face, spec in convection:
            b.add(
                f"   Array<int> mk_{face}(mesh.bdr_attributes.Max()); mk_{face} = 0; mk_{face}[{attr[face]} - 1] = 1;",
                f"   ConstantCoefficient hTinf_{face}({_f(spec.h * spec.t_inf)});   // {face} Robin rhs",
                f"   ConstantCoefficient h_{face}({_f(spec.h)});                    // {face} Robin mass",
                field=f"physics.boundary.{face}",
            )
        for i, src in enumerate(surface_sources):
            b.add(
                f"   Array<int> mk_slit_{i}(mesh.bdr_attributes.Max()); mk_slit_{i} = 0; "
                f"mk_slit_{i}[{attr[src.face]} - 1] = 1;",
                field=f"physics.surface_sources.{i}.face",
            )
            b.add(
                *_slit_surface_coef_lines(src, i),
                field=f"physics.surface_sources.{i}",
            )
        b.blank()

    # ---------- RHS ----------
    b.add(
        "   // ---------- RHS: ∫f w − ∮q_out w + ∮q_abs w + ∮h T_inf w ----------",
        "   LinearForm b(&fespace);",
    )
    if dsl.domain.mesh.backend == "gmsh":
        regs = dsl.physics.regions
        b.add(f"   Vector f_vec({len(regs)});")
        for i, r in enumerate(regs):
            b.add(
                f"   f_vec({i}) = {_f(r.source)};   // {r.name} (attr {i + 1})",
                field=f"physics.regions.{i}.source",
            )
        b.add("   PWConstCoefficient f_coef(f_vec);")
    else:
        b.add(*_source_coef_lines(dsl.physics.source, dim), field="physics.source")
    b.add("   b.AddDomainIntegrator(new DomainLFIntegrator(f_coef));")
    for face, spec in neumann:
        if spec.flux == 0.0:
            continue  # adiabatic: no contribution
        b.add(f"   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(q_{face}), mk_{face});   // {face}")
    for face, _spec in convection:
        b.add(f"   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(hTinf_{face}), mk_{face});   // {face} (Robin)")
    for i, src in enumerate(surface_sources):
        b.add(
            f"   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(qslit_{i}), mk_slit_{i});"
            f"   // {src.face} absorbed slit",
            field=f"physics.surface_sources.{i}",
        )
    b.add("   b.Assemble();")
    b.blank()

    # ---------- Bilinear form ----------
    b.add(
        "   // ---------- Bilinear: a(T,w) = ∫ k ∇T·∇w  +  ∮ h T w dS (Robin) ----------",
        "   BilinearForm a(&fespace);",
    )
    if dsl.domain.mesh.backend == "gmsh":
        regs = dsl.physics.regions
        b.add(f"   Vector k_vec({len(regs)});")
        for i, r in enumerate(regs):
            b.add(
                f"   k_vec({i}) = {_f(r.conductivity)};   // {r.name} (attr {i + 1})",
                field=f"physics.regions.{i}.conductivity",
            )
        b.add("   PWConstCoefficient k_coef(k_vec);")
    else:
        b.add(
            _scalar_coefficient("k_coef", material.conductivity),
            field="physics.material.conductivity",
        )
    b.add("   a.AddDomainIntegrator(new DiffusionIntegrator(k_coef));")
    for face, _spec in convection:
        b.add(f"   a.AddBoundaryIntegrator(new BoundaryMassIntegrator(h_{face}), mk_{face});   // {face} (Robin)")
    b.add("   a.Assemble();")
    b.blank()

    # ---------- Form linear system ----------
    b.add(
        "   // ---------- Form linear system ----------",
        "   SparseMatrix A;",
        "   Vector B, X;",
        "   a.FormLinearSystem(ess_tdof_list, T, b, A, X, B);",
    )
    b.blank()

    # ---------- Solve ----------
    solver_class = _SOLVER_CLASS[dsl.numerics.solver.type]
    b.add("   // ---------- Solve ----------")
    b.add(f"   {solver_class} solver;", field="numerics.solver.type")
    b.add("   solver.SetOperator(A);")
    if dsl.numerics.solver.preconditioner == "jacobi":
        b.add(
            "   DSmoother M(A);                       // Jacobi (diagonal scaling)",
            "   solver.SetPreconditioner(M);",
            field="numerics.solver.preconditioner",
        )
    b.add(f"   solver.SetRelTol({_f(dsl.numerics.solver.tol)});", field="numerics.solver.tol")
    b.add(f"   solver.SetMaxIter({dsl.numerics.solver.max_iter});", field="numerics.solver.max_iter")
    b.add("   solver.SetPrintLevel(1);",
          "   const auto solve_start = std::chrono::steady_clock::now();",
          "   solver.Mult(B, X);",
          "   const double solve_ms = std::chrono::duration<double, std::milli>("
          "std::chrono::steady_clock::now()-solve_start).count();")
    b.blank()
    b.add(
        "   // Independently recompute the unpreconditioned algebraic residual.",
        "   // Solver-internal norms can change when the preconditioner changes.",
        "   Vector true_residual(B.Size());",
        "   A.Mult(X, true_residual);",
        "   true_residual -= B;",
        "   const double true_residual_l2 = true_residual.Norml2();",
        "   const double rhs_l2 = B.Norml2();",
    )
    b.add("   a.RecoverFEMSolution(X, b, T);")
    b.blank()

    if exact is not None:
        b.add(*_verification_lines(exact))
        b.blank()
    if estimate_error:
        b.add(*_zz_lines(dsl.numerics.fem.order))
        b.blank()

    # ---------- Diagnostics (machine-readable; for the agent's diagnose→fix loop) ----------
    # A single JSON line between stable markers so a downstream parser can
    # grep it out of the solver's own (noisier) print and json.loads it.
    b.add("   // ---------- Diagnostics (machine-readable JSON for the agent) ----------")
    b.add(
        '   cout << "===DIAG_BEGIN===" << endl;',
        '   cout.precision(17);',
        '   cout << "{"',
        '        << "\\"converged\\": "      << (solver.GetConverged() ? "true" : "false")',
        '        << ", \\"iterations\\": "    << solver.GetNumIterations()',
        '        << ", \\"backend\\": \\"cpu\\""',
        '        << ", \\"real_bytes\\": " << sizeof(real_t)',
        '        << ", \\"solve_ms\\": " << solve_ms',
        '        << ", \\"final_residual\\": " << solver.GetFinalNorm()',
        '        << ", \\"initial_residual\\": " << solver.GetInitialNorm()',
        '        << ", \\"true_residual_l2\\": " << true_residual_l2',
        '        << ", \\"rhs_l2\\": " << rhs_l2',
        '        << ", \\"residual_norm\\": \\"l2_unpreconditioned_eliminated_system\\""',
        '        << ", \\"essential_tdofs\\": " << ess_tdof_list.Size()',
        '        << ", \\"ndofs\\": "         << fespace.GetTrueVSize()',
        '        << ", \\"num_elements\\": "  << mesh.GetNE()',
        '        << ", \\"num_materials\\": " << mesh.attributes.Max()',
        '        << ", \\"num_bdr_attr\\": "  << mesh.bdr_attributes.Max()',
        '        << ", \\"nonfinite_nodes\\": " << T.CheckFinite()',
        '        << ", \\"T_min\\": "         << T.Min()',
        '        << ", \\"T_max\\": "         << T.Max()',
        '        << ", \\"T_mean\\": "        << (T.Sum() / T.Size())',
        *(['        << ", \\"zz\\": " << zz_json.str()'] if estimate_error else []),
        *(_VERIFY_DIAG_LINES if exact is not None else ()),
        '        << "}" << endl;',
        '   cout << "===DIAG_END===" << endl;',
    )
    b.blank()

    # ---------- Output (ParaView, ASCII) ----------
    name = dsl.output.name
    order = dsl.numerics.fem.order
    b.add("   // ---------- Output (ParaView, ASCII) ----------")
    b.add(f'   ParaViewDataCollection pvdc("{name}", &mesh);', field="output.name")
    b.add(
        "   pvdc.SetDataFormat(VTKFormat::ASCII);",
        # Linear VTU output (no high-order Lagrange cells): writes standard cells
        # with shared connectivity so ParaView renders a proper FE surface, not
        # scattered points. order>1 is subdivided into linear sub-cells for viz.
        f"   pvdc.SetLevelsOfDetail({order});",
        '   pvdc.RegisterField("temperature", &T);',
        "   pvdc.SetCycle(0);",
        "   pvdc.SetTime(0.0);",
        "   pvdc.Save();",
    )
    b.add(f'   cout << "wrote ParaView collection: " << "{name}" << endl;', field="output.name")
    if dump_solution:
        b.add(*_dump_lines(name))
    b.add("   return 0;", "}")

    return b.result()


def _render_transient(
    dsl: HeatDSL, *, dump_solution: bool = False,
    estimate_error: bool = False, max_dofs: int | None = None, temporal_trace: bool = False,
) -> RenderResult:
    """Render a validated transient-heat DSL: ρc ∂T/∂t = ∇·(k∇T) + f (Backward Euler).

    Split T = w + T_D with w ≡ 0 on essential
    dofs, so each step solves the SPD system (M + dt·K) w^{n+1} = M w^n + dt(b − K T_D)
    under *homogeneous* essential BCs with the same symmetric system reused.
    A time-dependent lift additionally contributes -M(T_D^{n+1}-T_D^n).
    Boundary markers/coefficients live at function scope (alive through every Assemble).
    Verified against the steady limit (max|transient_∞ − steady| ~ 1e-7).
    """
    dom = dsl.domain
    dim = dom.dim
    faces = FACES_BY_DIM[dim]
    attr = FACE_ATTR[dim]
    loc = FACE_LOC[dim]
    bc = dsl.physics.boundary
    gmsh = dom.mesh.backend == "gmsh"
    regs = dsl.physics.regions
    tcfg = dsl.numerics.time
    source = dsl.physics.source
    initial_temperature = dsl.physics.initial_temperature
    spatial_initial = isinstance(initial_temperature, FieldExpression)
    time_body = (source.uses_time if isinstance(source, (FieldExpression, PiecewiseExpression))
                 else _is_moving(source))
    surface_sources = dsl.physics.surface_sources
    dynamic_slits = [(i, src) for i, src in enumerate(surface_sources) if _is_time_dependent_slit(src)]
    static_slits = [(i, src) for i, src in enumerate(surface_sources) if not _is_time_dependent_slit(src)]
    dynamic_load = time_body or bool(dynamic_slits)
    time_dirichlet = any(
        isinstance(v, DirichletBC) and (
            isinstance(v.temperature, TimeExpression)
            or isinstance(v.temperature, (FieldExpression, PiecewiseExpression)) and v.temperature.uses_time
        )
        for v in bc.values()
    )
    time_boundary_load = any(
        (isinstance(v,NeumannBC) and isinstance(v.flux,TimeExpression)) or
        (isinstance(v,ConvectionBC) and (isinstance(v.h,TimeExpression) or isinstance(v.t_inf,TimeExpression)))
        for v in bc.values())
    time_robin_matrix = any(isinstance(v,ConvectionBC) and isinstance(v.h,TimeExpression) for v in bc.values())
    refresh_rhs = time_dirichlet or time_boundary_load
    b = _Builder()

    # ---------- Header ----------
    header = [
        "// generated by agent-mfem DSL v1 (transient heat) — DO NOT EDIT MANUALLY",
        '#include "mfem.hpp"',
        "#include <cmath>",
        "#include <fstream>",
        "#include <iostream>",
    ]
    if estimate_error:
        header += ['#include <sstream>', '#include <iomanip>', '#include <algorithm>',
                   '#include <vector>', '#include <utility>']
    header += [
        "",
        "using namespace std;",
        "using namespace mfem;",
        "",
        "int main(int /*argc*/, char* /*argv*/[])",
        "{",
    ]
    b.add(*header)

    # ---------- Mesh ----------
    b.add("   // ---------- Mesh ----------")
    if gmsh:
        msh = dom.mesh.msh_file.rsplit("/", 1)[-1]
        b.add(f'   Mesh mesh("{msh}");', field="domain.mesh")
    else:
        el = _ELEMENT[dom.mesh.element]
        n = dom.mesh.resolution
        s = dom.size
        if dim == 2:
            mesh_line = (
                f"   Mesh mesh = Mesh::MakeCartesian2D({n[0]}, {n[1]}, {el}, "
                f"true, {_f(s[0])}, {_f(s[1])});"
            )
        else:
            mesh_line = (
                f"   Mesh mesh = Mesh::MakeCartesian3D({n[0]}, {n[1]}, {n[2]}, "
                f"{el}, {_f(s[0])}, {_f(s[1])}, {_f(s[2])});"
            )
        b.add(mesh_line, field="domain.mesh")
        origin = dom.origin or [0.0] * dim
        if any(o != 0.0 for o in origin):
            shift = ", ".join(_f(o) for o in origin)
            b.add(f"   // shift origin to ({shift})")
            b.add(
                "   for (int i = 0; i < mesh.GetNV(); ++i) {",
                "      double *v = mesh.GetVertex(i);",
            )
            for d in range(dim):
                b.add(f"      v[{d}] += {_f(origin[d])};")
            b.add("   }", field="domain.origin")
    if dom.mesh.refine > 0:
        b.add(
            f"   for (int i = 0; i < {dom.mesh.refine}; ++i) {{ mesh.UniformRefinement(); }}",
            field="domain.mesh",
        )
    b.add("   const int dim = mesh.Dimension();")
    b.blank()

    # ---------- FE space ----------
    b.add("   // ---------- FE space ----------")
    b.add(f"   H1_FECollection fec({dsl.numerics.fem.order}, dim);", field="numerics.fem.order")
    b.add(
        "   FiniteElementSpace fespace(&mesh, &fec);",
        '   cout << "ndofs = " << fespace.GetTrueVSize() << endl;',
    )
    if estimate_error and max_dofs is not None:
        b.add(
            f'   if (fespace.GetTrueVSize() > {int(max_dofs)}) {{',
            '      cout << "===DIAG_BEGIN===\\n{\\"zz_budget_exceeded\\":true,\\"ndofs\\":"',
            '           << fespace.GetTrueVSize() << "}\\n===DIAG_END===" << endl;',
            '      return 0;',
            '   }',
        )
    b.blank()

    dirichlet = [(f, bc[f]) for f in faces if isinstance(bc[f], DirichletBC)]
    neumann = [(f, bc[f]) for f in faces if isinstance(bc[f], NeumannBC)]
    convection = [(f, bc[f]) for f in faces if isinstance(bc[f], ConvectionBC)]

    # ---------- Essential (Dirichlet) BCs + lift T_D ----------
    b.add(
        "   // ---------- Essential BCs (Dirichlet) ----------",
        "   Array<int> ess_bdr(mesh.bdr_attributes.Max());",
        "   ess_bdr = 0;",
    )
    for face, _spec in dirichlet:
        b.add(
            f"   ess_bdr[{attr[face]} - 1] = 1;   // {face} ({loc[face]})",
            field=f"physics.boundary.{face}",
        )
    b.add(
        "   Array<int> ess_tdof_list;",
        "   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);",
    )
    b.blank()
    b.add("   GridFunction Td(&fespace);")
    if time_dirichlet:
        b.add("   // Reproject the time-dependent lift at each solved time.",
              "   auto update_Td = [&](double t) -> bool {", "   Td = 0.0;")
    else:
        b.add("   // ---------- Dirichlet lift T_D (held constant in time) ----------", "   Td = 0.0;")
    for face, spec in dirichlet:
        b.add(
            _dirichlet_projection(spec, attr[face], "Td") + f"   // {face}",
            field=f"physics.boundary.{face}",
        )
    if time_dirichlet:
        b.add('      if (Td.CheckFinite()) { cerr << "Nonfinite Dirichlet lift at t=" << t << endl; return false; }',
              "      return true;", "   };", "   if (!update_Td(0.0)) { return 2; }")
    b.blank()

    # ---------- Coefficients: k, ρc, f (PWConst per region / global constant) ----------
    b.add("   // ---------- Coefficients (k, ρc, f) ----------")
    if gmsh:
        b.add(f"   Vector k_vec({len(regs)});")
        for i, r in enumerate(regs):
            b.add(
                f"   k_vec({i}) = {_f(r.conductivity)};   // {r.name} (attr {i + 1})",
                field=f"physics.regions.{i}.conductivity",
            )
        b.add("   PWConstCoefficient k_coef(k_vec);")
        b.add(f"   Vector rhoc_vec({len(regs)});")
        for i, r in enumerate(regs):
            b.add(
                f"   rhoc_vec({i}) = {_f(r.density * r.specific_heat)};   // {r.name} ρc (attr {i + 1})",
                field=f"physics.regions.{i}.density",
            )
        b.add("   PWConstCoefficient rhoc_coef(rhoc_vec);")
        b.add(f"   Vector f_vec({len(regs)});")
        for i, r in enumerate(regs):
            b.add(
                f"   f_vec({i}) = {_f(r.source)};   // {r.name} (attr {i + 1})",
                field=f"physics.regions.{i}.source",
            )
        b.add("   PWConstCoefficient f_coef(f_vec);")
    else:
        m = dsl.physics.material
        b.add(
            _scalar_coefficient("k_coef", m.conductivity),
            field="physics.material.conductivity",
        )
        b.add(
            f"   ConstantCoefficient rhoc_coef({_f(m.density * m.specific_heat)});",
            field="physics.material.density",
        )
        b.add(*_source_coef_lines(dsl.physics.source, dim), field="physics.source")
    b.add(f"   const double dt = {_f(tcfg.dt)};", field="numerics.time.dt")
    b.add(f"   const double t_final = {_f(tcfg.t_end)};", field="numerics.time.t_end")
    initial_coefficient = (
        _field_coefficient("initial_temperature", initial_temperature)
        if spatial_initial else f"   const double T0 = {_f(initial_temperature)};"
    )
    b.add(initial_coefficient, field="physics.initial_temperature")
    b.blank()

    # ---------- Boundary markers + coefficients (function scope: alive through Assembles) ----------
    if time_boundary_load:
        b.add('   double boundary_time = 0.0;')
    if neumann or convection or surface_sources:
        b.add("   // ---------- Boundary markers + coefficients ----------")
    for face, spec in neumann:
        if spec.flux == 0.0:
            continue  # adiabatic
        b.add(
            f"   Array<int> mk_{face}(mesh.bdr_attributes.Max()); mk_{face} = 0; mk_{face}[{attr[face]} - 1] = 1;",
            _boundary_coefficient(f'q_{face}',f'-({_time_value_cpp(spec.flux)})',True)
            if isinstance(spec.flux,TimeExpression) else f"   ConstantCoefficient q_{face}({_f(-spec.flux)});   // {face} Neumann",
            field=f"physics.boundary.{face}",
        )
    for face, spec in convection:
        dynamic_h = isinstance(spec.h,TimeExpression)
        dynamic_robin = dynamic_h or isinstance(spec.t_inf,TimeExpression)
        product = f'({_time_value_cpp(spec.h)})*({_time_value_cpp(spec.t_inf)})' if dynamic_robin else _f(spec.h*spec.t_inf)
        b.add(
            f"   Array<int> mk_{face}(mesh.bdr_attributes.Max()); mk_{face} = 0; mk_{face}[{attr[face]} - 1] = 1;",
            _boundary_coefficient(f'hTinf_{face}',product,dynamic_robin),
            _boundary_coefficient(f'h_{face}',_time_value_cpp(spec.h),dynamic_h),
            _boundary_coefficient(f'hdt_{face}',f'dt*({_time_value_cpp(spec.h)})' if dynamic_h else _f(spec.h*tcfg.dt),dynamic_h),
            field=f"physics.boundary.{face}",
        )
    for i, src in enumerate(surface_sources):
        b.add(
            f"   Array<int> mk_slit_{i}(mesh.bdr_attributes.Max()); mk_slit_{i} = 0; "
            f"mk_slit_{i}[{attr[src.face]} - 1] = 1;",
            field=f"physics.surface_sources.{i}.face",
        )
        b.add(
            *_slit_surface_coef_lines(src, i),
            field=f"physics.surface_sources.{i}",
        )
    b.blank()

    # ---------- Load b = ∫ f w − ∮ q_out w + ∮ q_abs w + ∮ h T∞ w ----------
    b.add(
        "   // ---------- Load b = ∫f w − ∮q_out w + ∮q_abs w + ∮h T_inf w ----------",
        "   LinearForm bload(&fespace);",
    )
    if not time_body:
        b.add("   bload.AddDomainIntegrator(new DomainLFIntegrator(f_coef));")
    for face, spec in neumann:
        if spec.flux == 0.0:
            continue
        b.add(f"   bload.AddBoundaryIntegrator(new BoundaryLFIntegrator(q_{face}), mk_{face});   // {face}")
    for face, _spec in convection:
        b.add(f"   bload.AddBoundaryIntegrator(new BoundaryLFIntegrator(hTinf_{face}), mk_{face});   // {face}")
    for i, src in static_slits:
        b.add(
            f"   bload.AddBoundaryIntegrator(new BoundaryLFIntegrator(qslit_{i}), mk_slit_{i});"
            f"   // {src.face} static absorbed slit",
            field=f"physics.surface_sources.{i}",
        )
    b.add("   bload.Assemble();")
    b.blank()

    # ---------- Dynamic loads (time-varying; re-assembled each step) ----------
    if dynamic_load:
        b.add(
            "   // ---------- Dynamic load bdynamic (re-assembled each step) ----------",
            "   LinearForm bdynamic(&fespace);",
        )
        if time_body:
            b.add("   bdynamic.AddDomainIntegrator(new DomainLFIntegrator(f_coef));")
        for i, src in dynamic_slits:
            b.add(
                f"   bdynamic.AddBoundaryIntegrator(new BoundaryLFIntegrator(qslit_{i}), mk_slit_{i});"
                f"   // {src.face} moving/timed absorbed slit",
                field=f"physics.surface_sources.{i}",
            )
        b.blank()

    # ---------- Stiffness K = ∫ k∇T·∇w + ∮ h T w ----------
    b.add(
        "   // ---------- Stiffness K = ∫ k∇T·∇w + ∮ h T w (Robin) ----------",
        "   BilinearForm Kform(&fespace);",
        "   Kform.AddDomainIntegrator(new DiffusionIntegrator(k_coef));",
    )
    for face, _spec in convection:
        b.add(f"   Kform.AddBoundaryIntegrator(new BoundaryMassIntegrator(h_{face}), mk_{face});   // {face}")
    b.add("   Kform.Assemble();", "   Kform.Finalize();")
    b.blank()

    # ---------- Mass M = ∫ ρc T w ----------
    b.add(
        "   // ---------- Mass M = ∫ ρc T w ----------",
        "   BilinearForm Mform(&fespace);",
        "   Mform.AddDomainIntegrator(new MassIntegrator(rhoc_coef));",
        "   Mform.Assemble();",
        "   Mform.Finalize();",
    )
    b.blank()

    # ---------- Implicit operator S = M + dt·K ----------
    b.add(
        "   // ---------- Implicit operator S = M + dt·K ----------",
        "   BilinearForm Sform(&fespace);",
        "   Sform.AddDomainIntegrator(new MassIntegrator(rhoc_coef));",
        "   ProductCoefficient k_dt(dt, k_coef);",
        "   Sform.AddDomainIntegrator(new DiffusionIntegrator(k_dt));",
    )
    for face, _spec in convection:
        b.add(f"   Sform.AddBoundaryIntegrator(new BoundaryMassIntegrator(hdt_{face}), mk_{face});   // {face}")
    b.add(
        "   Sform.Assemble();",
        "   SparseMatrix Smat;",
        "   Sform.FormSystemMatrix(ess_tdof_list, Smat);",
    )
    b.blank()

    # ---------- g = b − K·T_D ; initial w = T0 − T_D (w ≡ 0 on essential) ----------
    b.add(
        "   // ---------- g = b − K·T_D ; initial w = T0 − T_D (w ≡ 0 on essential) ----------",
        "   Vector g(fespace.GetTrueVSize()), KTd(fespace.GetTrueVSize());",
        "   Kform.SpMat().Mult(Td, KTd);",
        "   g = bload;",
        "   g -= KTd;",
        "   GridFunction w(&fespace);",
    )
    b.add("   w.ProjectCoefficient(initial_temperature);" if spatial_initial else "   w = T0;",
          field="physics.initial_temperature")
    b.add(
        "   w -= Td;",
        "   for (int i = 0; i < ess_tdof_list.Size(); ++i) { w(ess_tdof_list[i]) = 0.0; }",
    )
    if dynamic_load or refresh_rhs:
        b.add("   Vector geff(g.Size());   // per-step forcing = static g + dynamic loads")
    if time_dirichlet:
        b.add("   Vector Td_previous(Td.Size()), delta_Td(Td.Size()), Mdelta_Td(Td.Size());")
    b.blank()

    # ---------- Solver for S (reused each step) ----------
    solver_class = _SOLVER_CLASS[dsl.numerics.solver.type]
    b.add("   // ---------- Solver for S (reused each step) ----------")
    b.add(f"   {solver_class} solver;", field="numerics.solver.type")
    b.add("   solver.SetOperator(Smat);")
    if dsl.numerics.solver.preconditioner == "jacobi":
        b.add(
            "   DSmoother Sprec(Smat);",
            "   solver.SetPreconditioner(Sprec);",
            field="numerics.solver.preconditioner",
        )
    b.add(f"   solver.SetRelTol({_f(dsl.numerics.solver.tol)});", field="numerics.solver.tol")
    b.add(f"   solver.SetMaxIter({dsl.numerics.solver.max_iter});", field="numerics.solver.max_iter")
    b.add("   solver.SetPrintLevel(0);")
    b.blank()

    # ---------- Output (ParaView, ASCII): save initial state ----------
    name = dsl.output.name
    order = dsl.numerics.fem.order
    b.add(
        "   // ---------- Output (ParaView, ASCII): save initial state ----------",
        "   GridFunction T(&fespace);",
        "   T = w;",
        "   T += Td;",
    )
    b.add(f'   ParaViewDataCollection pvdc("{name}", &mesh);', field="output.name")
    b.add(
        "   pvdc.SetDataFormat(VTKFormat::ASCII);",
        f"   pvdc.SetLevelsOfDetail({order});",
        '   pvdc.RegisterField("temperature", &T);',
        "   pvdc.SetCycle(0);",
        "   pvdc.SetTime(0.0);",
        "   pvdc.Save();",
    )
    b.blank()

    # ---------- Time stepping (Backward Euler) ----------
    b.add(
        "   // ---------- Time stepping (Backward Euler) ----------",
        "   const int nsteps = (int)(t_final / dt + 0.5);",
    )
    b.add(f"   const int save_every = {_effective_save_every(dsl)};", field="output.save_every")
    if temporal_trace:
        # Native float64 rows: nodal coordinates per axis, initial T, then every solved T.
        b.add(
            '   static_assert(sizeof(real_t) == sizeof(double), "temporal trace needs double precision");',
            '   ofstream fields("temporal_fields.bin", ios::binary | ios::trunc);',
            f'   const bool record_fields = (double(nsteps) + dim + 1) * T.Size() * sizeof(double) <= {MAX_TEMPORAL_TRACE_BYTES};',
            '   auto write_field = [&](const GridFunction &v) {',
            '      fields.write(reinterpret_cast<const char *>(v.HostRead()), v.Size() * sizeof(double));',
            '   };',
            '   if (record_fields) {',
            '      GridFunction position(&fespace);',
            '      for (int d = 0; d < dim; ++d) {',
            '         FunctionCoefficient coordinate([d](const Vector &x) { return x[d]; });',
            '         position.ProjectCoefficient(coordinate); write_field(position);',
            '      }',
            '      write_field(T);',
            '   }',
        )
    if estimate_error:
        b.add(
            '   ofstream zz_samples("zz_samples.jsonl"); zz_samples << setprecision(17);',
            '   string zz_worst = "{}", zz_final = "{}";',
            '   double zz_max_relative = -1.0, zz_worst_time = 0.0;',
            '   int zz_count = 0, zz_invalid = 0;',
        )
    b.add(
        "   Vector r(w.Size()), Mw(w.Size()), step_res(w.Size());",
        "   bool all_converged = true;",
        "   int last_iters = 0, max_iters = 0, unconverged_steps = 0, worst_res_step = 0;",
        "   double last_res = 0.0, worst_res_l2 = 0.0, worst_rhs_l2 = 0.0, worst_rel_res = -1.0, worst_res_time = 0.0;",
        "   bool any_nonfinite_res = false;",
        "   for (int n = 1; n <= nsteps; ++n)",
        "   {",
    )
    if time_boundary_load:
        b.add('      boundary_time = n * dt;', '      const double t = boundary_time;')
    if time_robin_matrix:
        for face,spec in convection:
            if isinstance(spec.h,TimeExpression):
                hvalue = _time_value_cpp(spec.h)
                b.add(f'      if (!std::isfinite({hvalue}) || ({hvalue}) <= 0.0) {{',
                      f'         cerr << "Invalid time-dependent h on {face} at t=" << t << endl; return 2;', '      }')
        # Update clears old values/elimination data; assembling without it would
        # accumulate Robin terms. Both K*Td and M+dt*K use the new-time h.
        b.add('      Kform.Update(); Kform.Assemble(); Kform.Finalize();',
              '      Sform.Update(); Sform.Assemble();',
              '      Sform.FormSystemMatrix(ess_tdof_list, Smat);',
              '      solver.SetOperator(Smat);')
        if dsl.numerics.solver.preconditioner == 'jacobi':
            b.add('      Sprec.SetOperator(Smat);')
    if time_boundary_load:
        b.add('      bload.Assemble();',
              '      if (bload.CheckFinite()) { cerr << "Nonfinite time-dependent boundary load" << endl; return 2; }')
    if time_dirichlet:
        b.add("      Td_previous = Td;",
              "      if (!update_Td(n * dt)) { return 2; }",
              "      delta_Td = Td; delta_Td -= Td_previous;",
              "      Mform.SpMat().Mult(delta_Td, Mdelta_Td);")
    if refresh_rhs:
        b.add("      Kform.SpMat().Mult(Td, KTd);", "      geff = bload; geff -= KTd;")
    if dynamic_load:
        if time_body:
            b.add("      f_coef.SetTime(n * dt);     // time-dependent body source")
        for i, _src in dynamic_slits:
            b.add(f"      qslit_{i}.SetTime(n * dt);   // moving/timed surface slit")
        b.add(
            "      bdynamic.Assemble();",
        )
        if not refresh_rhs:
            b.add("      geff = g;")
        b.add("      geff += bdynamic;")
    forcing = "geff" if dynamic_load or refresh_rhs else "g"
    b.add(
        "      Mform.SpMat().Mult(w, Mw);",
        "      r = Mw;",
        f"      r.Add(dt, {forcing});",
    )
    if time_dirichlet:
        b.add("      r -= Mdelta_Td;   // backward-Euler lift change, including consistent mass coupling")
    b.add(
        "      for (int i = 0; i < ess_tdof_list.Size(); ++i) { r(ess_tdof_list[i]) = 0.0; }",
        "      solver.Mult(r, w);",
        "      if (!solver.GetConverged()) { all_converged = false; ++unconverged_steps; }",
        "      last_iters = solver.GetNumIterations();",
        "      if (last_iters > max_iters) { max_iters = last_iters; }",
        "      last_res = solver.GetFinalNorm();",
        "      Smat.Mult(w, step_res);",
        "      step_res -= r;",
        "      const double step_res_l2 = step_res.Norml2();",
        "      const double step_rhs_l2 = r.Norml2();",
        "      if (!std::isfinite(step_res_l2) || !std::isfinite(step_rhs_l2)) {",
        "         any_nonfinite_res = true;",
        "      } else {",
        "         const double step_metric = step_rhs_l2 > 0.0 ? (step_res_l2 / step_rhs_l2) : step_res_l2;",
        "         if (step_metric > worst_rel_res) {",
        "            worst_rel_res = step_metric;",
        "            worst_res_l2 = step_res_l2;",
        "            worst_rhs_l2 = step_rhs_l2;",
        "            worst_res_step = n;",
        "            worst_res_time = n * dt;",
        "         }",
        "      }",
    )
    if estimate_error or temporal_trace:
        b.add("      T = w; T += Td;")
    if temporal_trace:
        b.add('      if (record_fields) { write_field(T); }')
    if estimate_error:
        b.add("      {")
        # Recreate the estimator for each new field: MFEM's cached estimates
        # otherwise only invalidate on mesh updates, not time/solution changes.
        b.add(*_zz_lines(dsl.numerics.fem.order))
        b.add(
            '         ++zz_count;',
            '         zz_final = zz_json.str();',
            '         if (zz_relative < 0 || !isfinite(zz_relative)) { ++zz_invalid; }',
            '         else if (zz_relative > zz_max_relative) {',
            '            zz_max_relative = zz_relative; zz_worst_time = n * dt;',
            '            zz_worst = zz_final;',
            '         }',
            '         zz_samples << "{\\"step\\":" << n << ",\\"time\\":" << n * dt',
            '                    << ",\\"zz\\":" << zz_final << "}\\n";',
            '      }',
        )
    b.add(
        "      if (n % save_every == 0 || n == nsteps)",
        "      {",
        "         T = w; T += Td;",
        "         pvdc.SetCycle(n);",
        "         pvdc.SetTime(n * dt);",
        "         pvdc.Save();",
        "      }",
        "   }",
        "   T = w; T += Td;",
    )
    b.blank()

    if estimate_error:
        b.add(
            '   zz_samples.flush();',
            '   ostringstream zz_json; zz_json << setprecision(17);',
            '   zz_json << "{\\"status\\":\\""',
            '           << ((zz_invalid == 0 && zz_count == nsteps && zz_count > 0 && zz_samples.good()) ? "ok" : "invalid_samples")',
            '           << "\\",\\"sampling\\":\\"all_solved_steps\\",\\"sample_count\\":" << zz_count',
            '           << ",\\"invalid_samples\\":" << zz_invalid',
            '           << ",\\"temporal_error_assessed\\":false,\\"worst_time\\":" << zz_worst_time',
            '           << ",\\"worst_sample\\":" << zz_worst',
            '           << ",\\"final_sample\\":" << zz_final << "}";',
        )

    # ---------- Diagnostics (machine-readable JSON for the agent) ----------
    b.add("   // ---------- Diagnostics (machine-readable JSON for the agent) ----------")
    b.add(
        '   cout << "===DIAG_BEGIN===" << endl;',
        '   cout.precision(17);',
        '   cout << "{"',
        '        << "\\"converged\\": "         << (all_converged ? "true" : "false")',
        '        << ", \\"steps\\": "            << nsteps',
        '        << ", \\"unconverged_steps\\": " << unconverged_steps',
        '        << ", \\"iterations\\": "       << max_iters',
        '        << ", \\"last_iterations\\": "  << last_iters',
        '        << ", \\"last_residual\\": "    << last_res',
        '        << ", \\"true_residual_l2\\": " << (any_nonfinite_res ? -1.0 : worst_res_l2)',
        '        << ", \\"rhs_l2\\": "           << (any_nonfinite_res ? -1.0 : worst_rhs_l2)',
        '        << ", \\"residual_norm\\": \\"l2_unpreconditioned_eliminated_system\\""',
        '        << ", \\"residual_scope\\": \\"worst_step\\""',
        '        << ", \\"worst_residual_step\\": " << worst_res_step',
        '        << ", \\"worst_residual_time\\": " << worst_res_time',
        '        << ", \\"essential_tdofs\\": "  << ess_tdof_list.Size()',
        '        << ", \\"ndofs\\": "            << fespace.GetTrueVSize()',
        '        << ", \\"num_elements\\": "    << mesh.GetNE()',
        '        << ", \\"num_materials\\": "   << mesh.attributes.Max()',
        '        << ", \\"num_bdr_attr\\": "    << mesh.bdr_attributes.Max()',
        '        << ", \\"nonfinite_nodes\\": " << T.CheckFinite()',
        '        << ", \\"t_final\\": "         << t_final',
        '        << ", \\"T_min\\": "           << T.Min()',
        '        << ", \\"T_max\\": "           << T.Max()',
        '        << ", \\"T_mean\\": "          << (T.Sum() / T.Size())',
        *(['        << ", \\"zz\\": " << zz_json.str()'] if estimate_error else []),
        '        << "}" << endl;',
        '   cout << "===DIAG_END===" << endl;',
    )
    b.add(f'   cout << "wrote ParaView collection: " << "{name}" << endl;', field="output.name")
    if dump_solution:
        b.add(*_dump_lines(name, time_expr="t_final"))
    b.add("   return 0;", "}")

    return b.result()
