"""Pydantic schema for the steady-heat DSL (v1, layered).

The DSL is the contract between the Agent and the C++ template, and the object
the field-level fixer edits. Design goals:

- **Physical, not MFEM-internal.** Boundaries are named faces (left/right/...),
  never raw attribute numbers — see `faces.py`.
- **Layered.** `problem / domain / physics / numerics / output`, so transient or
  coupled physics can be added later without reshuffling existing fields.
- **Self-validating.** Types, value ranges, dim/shape/element consistency, face
  validity and well-posedness are all enforced here.

Current scope: steady/transient heat, 2D rectangle / 3D box with optional cavities,
constant, Gaussian or formula body sources, moving slit surface fluxes, Dirichlet /
Neumann / convection (Robin) BCs, and CG / GMRES / BiCGSTAB with Jacobi or none.
"""

from __future__ import annotations

from math import isclose, isfinite
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from agent_mfem.dsl.faces import FACES_BY_DIM
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.time_function import TimeExpression

# ----------------------------------------------------------------------------
# problem
# ----------------------------------------------------------------------------


class Problem(BaseModel):
    type: Literal["steady_heat", "transient_heat"] = Field(
        "steady_heat",
        description="Simulation type: 'steady_heat' (default) or 'transient_heat' "
        "(ρc ∂T/∂t = ∇·(k∇T) + f, Backward Euler).",
    )


# ----------------------------------------------------------------------------
# domain (geometry + mesh)
# ----------------------------------------------------------------------------


class Mesh(BaseModel):
    element: Literal["quad", "tri", "hex", "tet"] = Field(
        ..., description="Element type. 2D: quad|tri. 3D: hex|tet."
    )
    resolution: list[int] = Field(
        ..., description="Element count per axis; length must equal dim, each >= 1. "
        "builtin: exact per-axis subdivisions. gmsh: density hint (→ characteristic length).",
    )
    refine: int = Field(
        0, ge=0, description="Uniform refinements after construction; each ×2^dim elements."
    )
    backend: Literal["builtin", "gmsh"] = Field(
        "builtin",
        description="'builtin' = MFEM Cartesian mesh (single material). "
        "'gmsh' = external gmsh mesh, required for multi-material / region sources.",
    )
    geometry: Literal["generate", "file"] = Field(
        "generate",
        description="gmsh only. 'generate' = build a .geo from physics.regions and optional domain.voids; "
        "'file' = mesh a user-provided .geo/.msh (see geo_file).",
    )
    geo_file: str | None = Field(
        None, description="gmsh+file: path to a user .geo (meshed by gmsh) or .msh (used as-is)."
    )
    msh_file: str = Field(
        "mesh.msh", description="gmsh: path to the .msh the generated C++ loads."
    )


# Absolute padding for OpenCASCADE surface bounding-box queries, in metres.
# Keep features separated by more than twice this value to avoid ambiguous tags.
VOID_BOUNDARY_TOLERANCE = 1e-6


class BoxVoid(BaseModel):
    """An axis-aligned enclosed cavity or z-through hole removed from the solid."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ..., pattern=r"^[A-Za-z][A-Za-z0-9_]*$",
        description="Unique cavity wall physical-group name; must not be an exterior face name.",
    )
    min: list[FiniteFloat] = Field(
        ..., min_length=3, max_length=3, description="Lower corner [x1,y1,z1], absolute metres."
    )
    max: list[FiniteFloat] = Field(
        ..., min_length=3, max_length=3, description="Upper corner [x2,y2,z2], absolute metres (not sizes)."
    )

    @model_validator(mode="after")
    def _check(self) -> "BoxVoid":
        if self.name in FACES_BY_DIM[3]:
            raise ValueError("void name must not reuse an exterior face name")
        if any(hi - lo <= 2 * VOID_BOUNDARY_TOLERANCE for lo, hi in zip(self.min, self.max)):
            raise ValueError("void max must exceed min by more than 2e-6 m on every axis")
        return self


class Domain(BaseModel):
    dim: Literal[2, 3]
    shape: Literal["rectangle", "box"] = Field(
        ..., description="'rectangle' for 2D, 'box' for 3D."
    )
    size: list[float] = Field(
        ..., description="Extent [Lx, Ly] (2D) or [Lx, Ly, Lz] (3D); all > 0."
    )
    origin: list[float] | None = Field(
        None, description="Lower corner; length must equal dim. Defaults to zeros."
    )
    mesh: Mesh
    voids: list[BoxVoid] = Field(
        default_factory=list,
        description="Separated enclosed box cavities or bottom-to-top (z) through holes. "
        "Requires 3D gmsh/generate with tet elements. "
        "Cavity walls are exported as physical surfaces and currently remain adiabatic.",
    )

    @model_validator(mode="after")
    def _check(self) -> "Domain":
        dim = self.dim
        if len(self.size) != dim:
            raise ValueError(f"domain.size must have length {dim} for dim={dim}")
        if any(s <= 0 for s in self.size):
            raise ValueError("domain.size entries must all be > 0")
        if self.origin is None:
            self.origin = [0.0] * dim
        elif len(self.origin) != dim:
            raise ValueError(f"domain.origin must have length {dim} for dim={dim}")
        if len(self.mesh.resolution) != dim:
            raise ValueError(f"mesh.resolution must have length {dim} for dim={dim}")
        if any(n < 1 for n in self.mesh.resolution):
            raise ValueError("mesh.resolution entries must all be >= 1")
        if dim == 2 and (self.shape != "rectangle" or self.mesh.element not in ("quad", "tri")):
            raise ValueError("dim=2 requires shape 'rectangle' and element in {quad,tri}")
        if dim == 3 and (self.shape != "box" or self.mesh.element not in ("hex", "tet")):
            raise ValueError("dim=3 requires shape 'box' and element in {hex,tet}")
        if self.voids:
            if dim != 3:
                raise ValueError("domain.voids requires a 3D box")
            if self.mesh.backend != "gmsh" or self.mesh.geometry != "generate":
                raise ValueError("domain.voids requires gmsh backend with geometry='generate'")
            if self.mesh.element != "tet":
                raise ValueError("OpenCASCADE box voids require mesh.element='tet'")
            if not all(isfinite(x) for x in [*self.origin, *self.size]):
                raise ValueError("void geometry requires finite domain origin and size")
            upper = [o + s for o, s in zip(self.origin, self.size)]
            if not all(isfinite(x) for x in upper):
                raise ValueError("void geometry requires finite domain upper bounds")
            names = [v.name for v in self.voids]
            if len(names) != len(set(names)):
                raise ValueError("void names must be unique")
            clearance = 2 * VOID_BOUNDARY_TOLERANCE
            for i, void in enumerate(self.voids):
                through_z = (isclose(void.min[2], self.origin[2], rel_tol=0, abs_tol=1e-12) and
                             isclose(void.max[2], upper[2], rel_tol=0, abs_tol=1e-12))
                # Snap only floating-point roundoff, not a thin remaining wall.
                if through_z:
                    void.min[2], void.max[2] = self.origin[2], upper[2]
                axes = range(2) if through_z else range(3)
                if any(void.min[a] - self.origin[a] <= clearance or
                       upper[a] - void.max[a] <= clearance for a in axes):
                    raise ValueError(
                        f"void '{void.name}' must be strictly inside the domain with >2e-6 m wall thickness, "
                        "or span exactly bottom to top in z with >2e-6 m x/y wall thickness; "
                        "one-sided openings and x/y-through holes are not supported"
                    )
                for other in self.voids[:i]:
                    if not any(void.min[a] - other.max[a] > clearance or
                               other.min[a] - void.max[a] > clearance for a in range(3)):
                        raise ValueError(
                            f"voids '{other.name}' and '{void.name}' overlap, touch, or are too close; "
                            "need separation >2e-6 m on at least one axis"
                        )
        return self


# ----------------------------------------------------------------------------
# physics (material + source + boundary)
# ----------------------------------------------------------------------------


class Material(BaseModel):
    conductivity: Annotated[FiniteFloat, Field(gt=0)] | FieldExpression = Field(
        ..., description="Isotropic conductivity k, W/(m·K). Positive constant or "
        "strictly positive spatial formula using global coordinates and no t. "
        "Formulas require a single builtin material."
    )
    density: float | None = Field(
        None, gt=0, description="Density ρ, kg/m^3. Required for transient_heat (→ ρc)."
    )
    specific_heat: float | None = Field(
        None, gt=0, description="Specific heat capacity c, J/(kg·K). Required for transient_heat."
    )


class ConstantSource(BaseModel):
    type: Literal["constant"] = "constant"
    value: float = Field(0.0, description="Constant volumetric heat source f, W/m^3. 0 = none.")


class Waypoint(BaseModel):
    """One node of a custom hotspot path: the center is at `point` at time `t`."""

    t: float = Field(..., description="Time at this waypoint (s).")
    point: list[float] = Field(..., description="Hotspot center at time t; length == dim.")


class GaussianSource(BaseModel):
    """A localized Gaussian body source f(x) = amplitude·exp(-|x-c(t)|²/2σ²), W/m^3.

    Center position c(t) is given one of three ways (mutually exclusive):
    - static: `center` only → fixed hotspot (steady or transient);
    - linear: `center` + `velocity` → c(t) = center + velocity·t (transient);
    - custom path: `path` = waypoints → c(t) is the piecewise-linear interpolation
      of the waypoints, clamped to the endpoints outside [t0, tN] (transient).
    Single isotropic σ."""

    type: Literal["gaussian"]
    amplitude: float = Field(..., description="Peak volumetric source at the center, W/m^3.")
    sigma: float = Field(..., gt=0, description="Gaussian width σ (m), isotropic.")
    center: list[float] | None = Field(
        None,
        description="Center [x,y] (2D) or [x,y,z] (3D) in absolute coords (m); length == dim. "
        "Omit when `path` is given.",
    )
    velocity: list[float] | None = Field(
        None,
        description="Optional drift velocity [vx,vy(,vz)] (m/s) used with `center`, length == dim. "
        "None/zero = static; nonzero = moving (transient only).",
    )
    path: list[Waypoint] | None = Field(
        None,
        description="Custom piecewise-linear path: ≥2 waypoints with strictly increasing t; the "
        "center is linearly interpolated (clamped outside [t0,tN]). Transient only; mutually "
        "exclusive with center/velocity.",
    )


# Discriminated union: `type` selects the body source representation.
Source = Annotated[
    Union[ConstantSource, GaussianSource, FieldExpression, PiecewiseExpression],
    Field(discriminator="type"),
]


class SlitSurfaceSource(BaseModel):
    """Finite rectangular heat-flux slit moving tangentially over a 3D boundary face.

    ``center`` and ``velocity`` use the face-local coordinate order documented in
    ``faces.FACE_TANGENT_AXES``.  ``peak_flux`` is positive *into* the solid, unlike
    ``NeumannBC.flux`` which follows the outward-flux sign convention.
    """

    type: Literal["slit"] = "slit"
    face: str = Field(..., description="Named 3D face carrying the slit heat flux.")
    peak_flux: float = Field(..., gt=0, description="Absorbed heat flux into the solid, W/m^2.")
    length: float = Field(..., gt=0, description="Full slit length along its local major axis, m.")
    width: float = Field(..., gt=0, description="Full slit width along its local minor axis, m.")
    angle_deg: float = Field(
        0.0,
        description="Major-axis angle in the face-local plane, degrees from the first tangent axis.",
    )
    edge_smoothing: float = Field(
        0.0,
        ge=0,
        description="Optional tanh edge-transition length, m. 0 gives an ideal hard-edged slit.",
    )
    center: list[float] = Field(
        ...,
        description="Initial center in face-local coordinates [u,v], m.",
    )
    velocity: list[float] = Field(
        default_factory=lambda: [0.0, 0.0],
        description="Constant face-local scan velocity [vu,vv], m/s. Nonzero requires transient_heat.",
    )
    active_time: list[float] | None = Field(
        None,
        description="Optional exposure window [t_start,t_end] in seconds; active at both endpoints.",
    )


class Region(BaseModel):
    """A named material block (gmsh backend). Becomes a gmsh physical group; its
    1-based order in physics.regions is its MFEM element attribute."""

    name: str = Field(..., description="Block name, e.g. 'steel'. Used as the gmsh physical-group name.")
    box: list[float] | None = Field(
        None,
        description="geometry='generate': axis-aligned extent in absolute coords, "
        "[x0,y0,x1,y1] (2D) or [x0,y0,z0,x1,y1,z1] (3D). Inclusion boxes must not "
        "overlap; together with one optional background region (box omitted = fills "
        "the rest, the 'matrix') they cover the domain. Omit also for geometry='file'.",
    )
    conductivity: float = Field(..., gt=0, description="k in this block, W/(m·K).")
    source: float = Field(0.0, description="Volumetric heat source f in this block, W/m^3.")
    density: float | None = Field(
        None, gt=0, description="Density ρ in this block, kg/m^3. Required for transient_heat."
    )
    specific_heat: float | None = Field(
        None, gt=0, description="Specific heat c in this block, J/(kg·K). Required for transient_heat."
    )


class DirichletBC(BaseModel):
    type: Literal["dirichlet"]
    temperature: FiniteFloat | TimeExpression | FieldExpression | PiecewiseExpression = Field(
        ..., description="Boundary temperature in °C: number or formula in global coordinates. "
        "For transient heat, use t in seconds or a piecewise formula over time intervals."
    )


class NeumannBC(BaseModel):
    type: Literal["neumann"]
    flux: FiniteFloat | TimeExpression = Field(
        0.0, description="Outward flux q=-k*dT/dn in W/m²: constant or transient time-expression object. "
        "Negative means heat entering the solid; 0 = adiabatic."
    )


class ConvectionBC(BaseModel):
    type: Literal["convection"]
    h: Annotated[FiniteFloat,Field(gt=0)] | TimeExpression = Field(
        ..., description="Convection h in W/(m²*K): positive constant or transient expression, strictly positive over the whole interval.")
    t_inf: FiniteFloat | TimeExpression = Field(
        ..., description="Ambient temperature in °C: constant or transient expression with t in seconds.")


# Discriminated union: `type` selects the BC variant.
BoundaryCondition = Annotated[
    Union[DirichletBC, NeumannBC, ConvectionBC], Field(discriminator="type")
]


class Physics(BaseModel):
    material: Material | None = Field(
        None, description="Single global material (builtin backend). Ignored when regions are set."
    )
    source: Source = Field(
        default_factory=ConstantSource,
        description="Volumetric heat source in W/m^3. Field expressions and piecewise sources "
        "use global coordinates and require a single builtin material. Time is in seconds, "
        "for transient heat only.",
    )
    surface_sources: list[SlitSurfaceSource] = Field(
        default_factory=list,
        description="Additive localized heat fluxes on exterior faces; independent of boundary cooling.",
    )
    regions: list[Region] = Field(
        default_factory=list,
        description="Material blocks for the gmsh backend; each carries its own k and source. "
        "When non-empty, supersedes the global material/source.",
    )
    initial_temperature: FiniteFloat | FieldExpression | None = Field(
        None, description="Initial temperature T0 (°C), uniform or a formula in global "
        "coordinates at t=0. Required for transient_heat.",
    )
    boundary: dict[str, BoundaryCondition] = Field(
        default_factory=dict,
        description="Map face name -> BC. Faces left/right/bottom/top (+front/back in 3D). "
        "Omitted faces default to adiabatic (neumann flux=0).",
    )

    @field_validator("source", mode="before")
    @classmethod
    def _default_source_type(cls, v: Any) -> Any:
        # Back-compat: legacy `{"value": ...}` with no discriminator → constant.
        if isinstance(v, dict):
            if v.get("type") != "piecewise" and ("branches" in v or "default" in v):
                raise ValueError("piecewise source requires type='piecewise'")
            if "type" not in v:
                return {**v, "type": "constant"}
        return v


# ----------------------------------------------------------------------------
# numerics (fem + solver)
# ----------------------------------------------------------------------------


class FEM(BaseModel):
    order: int = Field(1, ge=1, description="H1 polynomial order.")


class Solver(BaseModel):
    type: Literal["cg", "gmres", "bicgstab"] = Field(
        "cg", description="Krylov method. Steady heat is SPD → 'cg' preferred."
    )
    preconditioner: Literal["none", "jacobi"] = Field("jacobi")
    tol: float = Field(1e-8, gt=0, description="Relative tolerance.")
    max_iter: int = Field(1000, gt=0)
    backend: Literal["cpu", "metal_uma", "auto"] = Field(
        "cpu",
        description="Execution backend: 'cpu' (default MFEM CPU sparse), "
        "'metal_uma' (fused Metal UMA + JPDC 2026 operator for 3D hex p=2/p=4 steady diffusion), "
        "or 'auto' (enable Metal UMA automatically when eligible and problem size warrants GPU).",
    )
    geometry_mode: Literal["auto", "precomputed", "trilinear", "parallelepiped"] = Field(
        "auto",
        description="Metal UMA geometric factor mode: 'auto' (element-type-adaptive), "
        "'precomputed', 'trilinear' (JPDC Alg. 2), or 'parallelepiped' (JPDC Alg. 3).",
    )


class Time(BaseModel):
    """Time-stepping for transient_heat (integrate t ∈ [0, t_end])."""

    t_end: FiniteFloat = Field(..., gt=0, description="End time (s).")
    dt: FiniteFloat = Field(..., gt=0, description="Time step Δt (s). Backward Euler is unconditionally stable.")
    scheme: Literal["backward_euler"] = Field(
        "backward_euler", description="Time integrator (v1: backward_euler)."
    )

    def simulation_horizon(self) -> float:
        """Include the final rounded fixed step when it overshoots t_end."""
        steps = self.t_end / self.dt
        if not isfinite(steps):
            raise ValueError("numerics.time: t_end / dt must be finite")
        end = max(self.t_end, self.dt * int(steps + 0.5))
        if not isfinite(end):
            raise ValueError("numerics.time: simulation horizon must be finite")
        return end


class Numerics(BaseModel):
    fem: FEM = Field(default_factory=FEM)
    solver: Solver = Field(default_factory=Solver)
    time: Time | None = Field(
        None, description="Time-stepping config; required for problem.type='transient_heat'."
    )


# ----------------------------------------------------------------------------
# output + top level
# ----------------------------------------------------------------------------


class Output(BaseModel):
    name: str = Field(
        "solution",
        description="ParaView collection name. Writes <name>/<name>.pvd + ASCII .vtu, "
        "openable directly in ParaView.",
    )
    save_every: int | None = Field(
        None,
        ge=1,
        description="transient: save a ParaView frame every N time steps (final step always "
        "saved). None = auto: pick N from t_end/dt so a bounded number of frames is written.",
    )


class HeatDSL(BaseModel):
    """Top-level steady-heat DSL document."""

    problem: Problem = Field(default_factory=Problem)
    domain: Domain
    physics: Physics
    numerics: Numerics = Field(default_factory=Numerics)
    output: Output = Field(default_factory=Output)

    @model_validator(mode="after")
    def _check_backend(self) -> "HeatDSL":
        mesh = self.domain.mesh
        regions = self.physics.regions
        material = self.physics.material
        if mesh.backend != "builtin":
            if isinstance(self.physics.source, (FieldExpression, PiecewiseExpression)):
                raise ValueError("physics.source expression requires a single builtin material")
            if material is not None and isinstance(material.conductivity, FieldExpression):
                raise ValueError("physics.material.conductivity expression requires a single builtin material")

        if self.domain.voids:
            # Normalize a single global material into the representation already
            # consumed by the gmsh C++ renderer. The removed volume has no material.
            if not isinstance(self.physics.source, ConstantSource):
                raise ValueError("box voids currently support only constant body sources, not gaussian")
            if not regions:
                if material is None:
                    raise ValueError("box voids need physics.material or one physics.regions entry")
                regions = [Region(name="solid", source=self.physics.source.value, **material.model_dump())]
                self.physics.regions = regions
                self.physics.material = None
                self.physics.source = ConstantSource()
            if len(regions) != 1:
                raise ValueError("box voids currently support a single material region only")
            region = regions[0]
            outer = [*self.domain.origin,
                     *(o + s for o, s in zip(self.domain.origin, self.domain.size))]
            if region.box is not None:
                if len(region.box) != 6 or not all(
                    isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(region.box, outer)
                ):
                    raise ValueError("with box voids, the material region box must match the outer domain or be omitted")
            return self

        if mesh.backend == "builtin":
            if regions:
                raise ValueError("physics.regions requires domain.mesh.backend='gmsh'")
            if self.physics.material is None:
                raise ValueError("builtin backend needs physics.material.conductivity")
            return self

        # gmsh backend
        if mesh.geometry == "file":
            if not mesh.geo_file:
                raise ValueError("mesh.geometry='file' needs mesh.geo_file")
            if not regions:
                raise ValueError("mesh.geometry='file' still needs physics.regions to bind k/source by name")
            return self

        # gmsh + generate: inclusion boxes + an optional single background region
        # (box omitted) fill the domain. A region with a box is an inclusion; at
        # most one region may omit its box to act as the background "matrix".
        if not regions:
            raise ValueError("gmsh 'generate' geometry needs at least one region")
        boxless = [r.name for r in regions if r.box is None]
        if len(boxless) > 1:
            raise ValueError(
                f"geometry='generate' allows at most one background region "
                f"(box omitted = fills the rest); got {boxless}"
            )
        from agent_mfem.dsl.tiling import grid_cells  # local import: avoids cycle

        boxes = [r.box for r in regions]  # None entry = background; grid_cells checks gaps/overlaps
        grid_cells(self.domain.dim, self.domain.origin, self.domain.size, boxes)
        return self

    @model_validator(mode="after")
    def _check_boundary(self) -> "HeatDSL":
        valid = FACES_BY_DIM[self.domain.dim]
        bc = self.physics.boundary

        unknown = [f for f in bc if f not in valid]
        if unknown:
            raise ValueError(
                f"unknown/invalid faces {unknown} for dim={self.domain.dim}; "
                f"valid faces are {list(valid)}"
            )
        # Fill omitted faces with adiabatic Neumann, in canonical order.
        filled: dict[str, BoundaryCondition] = {}
        for face in valid:
            filled[face] = bc.get(face) or NeumannBC(type="neumann", flux=0.0)
        self.physics.boundary = filled

        # Steady pure-Neumann is singular; transient is regularized by the initial
        # condition + mass term, so all-Neumann is fine there.
        if self.problem.type != "transient_heat" and not any(
            isinstance(s, (DirichletBC, ConvectionBC)) for s in filled.values()
        ):
            raise ValueError(
                "need at least one dirichlet or convection BC "
                "(pure-Neumann steady heat is singular / non-unique)"
            )
        return self

    @model_validator(mode="after")
    def _check_transient(self) -> "HeatDSL":
        """transient_heat needs time-stepping, an initial temperature, and ρc."""
        expressions = [value for bc in self.physics.boundary.values()
                       for value in (getattr(bc,key,None) for key in ('temperature','flux','h','t_inf'))
                       if isinstance(value,TimeExpression)]
        if self.problem.type != "transient_heat":
            if expressions:
                raise ValueError("time-dependent boundary data requires transient_heat")
            return self
        if self.numerics.time is None:
            raise ValueError("transient_heat needs numerics.time (t_end, dt)")
        if self.physics.initial_temperature is None:
            raise ValueError("transient_heat needs physics.initial_temperature")
        time = self.numerics.time
        end = time.simulation_horizon()
        for expression in expressions:
            expression.bounds(0.,end)
        for face,bc in self.physics.boundary.items():
            if isinstance(bc,ConvectionBC) and (isinstance(bc.h,TimeExpression) or isinstance(bc.t_inf,TimeExpression)):
                hlo,hhi = bc.h.bounds(0.,end) if isinstance(bc.h,TimeExpression) else (bc.h,bc.h)
                tlo,thi = bc.t_inf.bounds(0.,end) if isinstance(bc.t_inf,TimeExpression) else (bc.t_inf,bc.t_inf)
                if hlo<=0:
                    raise ValueError(f"physics.boundary.{face}.h(t) must remain strictly positive")
                if not all(isfinite(v) for v in (hlo*tlo,hlo*thi,hhi*tlo,hhi*thi,time.dt*hhi)):
                    raise ValueError(f"physics.boundary.{face}: nonfinite h*T_inf or dt*h")
        if self.physics.regions:
            for r in self.physics.regions:
                if r.density is None or r.specific_heat is None:
                    raise ValueError(
                        f"transient region '{r.name}' needs density and specific_heat (→ ρc)"
                    )
        else:
            m = self.physics.material
            if m is None or m.density is None or m.specific_heat is None:
                raise ValueError(
                    "transient_heat needs physics.material.density and specific_heat (→ ρc)"
                )
        return self

    @model_validator(mode="after")
    def _check_field_expressions(self) -> "HeatDSL":
        transient = self.problem.type == "transient_heat"
        time = self.numerics.time if transient else None
        end = time.simulation_horizon() if time else 0.0
        initial = self.physics.initial_temperature
        source = self.physics.source
        material = self.physics.material
        origin, size = self.domain.origin, self.domain.size
        external_geometry = self.domain.mesh.backend == "gmsh" and self.domain.mesh.geometry == "file"
        if material is not None and isinstance(material.conductivity, FieldExpression):
            conductivity = material.conductivity
            if conductivity.uses_time:
                raise ValueError("physics.material.conductivity expression cannot use t")
            try:
                lower, upper = conductivity.bounds(origin, size)
            except ValueError as exc:
                raise ValueError(f"physics.material.conductivity: {exc}") from exc
            if lower <= 0:
                raise ValueError("physics.material.conductivity expression must remain strictly positive")
            if time is not None and not isfinite(time.dt * upper):
                raise ValueError("physics.material.conductivity: nonfinite dt * conductivity")
        if isinstance(initial, FieldExpression):
            if not transient:
                raise ValueError("physics.initial_temperature expression requires transient_heat")
            if initial.uses_time:
                raise ValueError("physics.initial_temperature expression cannot use t")
            if external_geometry:
                raise ValueError("physics.initial_temperature expression needs generated geometry to validate spatial bounds")
            try:
                initial.bounds(origin, size)
            except ValueError as exc:
                raise ValueError(f"physics.initial_temperature: {exc}") from exc
        if isinstance(source, (FieldExpression, PiecewiseExpression)):
            if source.uses_time and not transient:
                raise ValueError("physics.source expression using t requires transient_heat")
            try:
                source.bounds(origin, size, t_end=end)
            except ValueError as exc:
                raise ValueError(f"physics.source: {exc}") from exc
        for face, bc in self.physics.boundary.items():
            if not isinstance(bc, DirichletBC) or not isinstance(
                bc.temperature, (FieldExpression, PiecewiseExpression)
            ):
                continue
            field_path = f"physics.boundary.{face}.temperature"
            if bc.temperature.uses_time and not transient:
                raise ValueError(f"{field_path} expression using t requires transient_heat")
            if external_geometry:
                raise ValueError(f"{field_path} expression needs generated geometry to validate spatial bounds")
            try:
                bc.temperature.bounds(origin, size, t_end=end, face=face)
            except ValueError as exc:
                raise ValueError(f"{field_path}: {exc}") from exc
        return self

    @model_validator(mode="after")
    def _check_source(self) -> "HeatDSL":
        """Gaussian source: exactly one position mode (center|path), lengths == dim, moving → transient."""
        src = self.physics.source
        if not isinstance(src, GaussianSource):
            return self
        dim = self.domain.dim
        if self.physics.regions:
            raise ValueError(
                "gaussian source requires the builtin backend (no physics.regions / multi-material)"
            )
        # exactly one of {center, path}
        if src.path is not None:
            if src.center is not None or src.velocity is not None:
                raise ValueError("gaussian source `path` is mutually exclusive with center/velocity")
            if len(src.path) < 2:
                raise ValueError("gaussian source `path` needs at least 2 waypoints")
            for w in src.path:
                if len(w.point) != dim:
                    raise ValueError(
                        f"gaussian path waypoint {w.point} length must equal domain.dim={dim}"
                    )
            ts = [w.t for w in src.path]
            if any(b <= a for a, b in zip(ts, ts[1:])):
                raise ValueError(f"gaussian path waypoint times must be strictly increasing, got {ts}")
            if self.problem.type != "transient_heat":
                raise ValueError("a gaussian source on a path is time-varying → needs transient_heat")
            return self
        # center mode (static or linear)
        if src.center is None:
            raise ValueError("gaussian source needs either `center` or `path`")
        if len(src.center) != dim:
            raise ValueError(
                f"gaussian source center {src.center} length must equal domain.dim={dim}"
            )
        if src.velocity is not None:
            if len(src.velocity) != dim:
                raise ValueError(
                    f"gaussian source velocity {src.velocity} length must equal domain.dim={dim}"
                )
            if any(v != 0.0 for v in src.velocity) and self.problem.type != "transient_heat":
                raise ValueError(
                    "a moving gaussian source (nonzero velocity) is time-varying "
                    "→ needs problem.type='transient_heat'"
                )
        return self

    @model_validator(mode="after")
    def _check_surface_sources(self) -> "HeatDSL":
        """Moving rectangular slits are 3D face loads and must not overlap essential BCs."""
        sources = self.physics.surface_sources
        if not sources:
            return self
        if self.domain.dim != 3:
            raise ValueError("slit surface heat sources require a 3D domain")

        valid = FACES_BY_DIM[3]
        for i, src in enumerate(sources):
            prefix = f"physics.surface_sources.{i}"
            if src.face not in valid:
                raise ValueError(
                    f"{prefix}.face={src.face!r} is invalid; valid 3D faces are {list(valid)}"
                )
            if len(src.center) != 2:
                raise ValueError(f"{prefix}.center must have length 2 in face-local coordinates")
            if len(src.velocity) != 2:
                raise ValueError(f"{prefix}.velocity must have length 2 in face-local coordinates")
            if src.edge_smoothing > 0.5 * min(src.length, src.width):
                raise ValueError(
                    f"{prefix}.edge_smoothing must not exceed half the smaller slit dimension"
                )
            if src.active_time is not None:
                if len(src.active_time) != 2:
                    raise ValueError(f"{prefix}.active_time must be [t_start,t_end]")
                t0, t1 = src.active_time
                if t0 < 0 or t1 <= t0:
                    raise ValueError(f"{prefix}.active_time needs 0 <= t_start < t_end")
            time_dependent = any(v != 0.0 for v in src.velocity) or src.active_time is not None
            if time_dependent and self.problem.type != "transient_heat":
                raise ValueError(
                    f"{prefix} moves or has an exposure window and therefore needs transient_heat"
                )
            if isinstance(self.physics.boundary[src.face], DirichletBC):
                raise ValueError(
                    f"{prefix} cannot be applied on Dirichlet face {src.face!r}; "
                    "use an adiabatic/neumann or convection boundary there"
                )
        return self

    def normalized(self) -> dict[str, Any]:
        """Canonical dict with all defaults filled (origin, omitted faces, ...)."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeatDSL":
        return cls.model_validate(data)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Canonical JSON Schema — suitable for LLM-side filling."""
        return cls.model_json_schema()
