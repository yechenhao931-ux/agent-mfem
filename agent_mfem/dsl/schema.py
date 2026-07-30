"""Pydantic schema for the steady-heat DSL (v1, layered).

The DSL is the contract between the Agent and the C++ template, and the object
the field-level fixer edits. Design goals:

- **Physical, not MFEM-internal.** Boundaries are named faces (left/right/...),
  never raw attribute numbers — see `faces.py`.
- **Layered.** `problem / domain / physics / numerics / output`, so transient or
  coupled physics can be added later without reshuffling existing fields.
- **Self-validating.** Types, value ranges, dim/shape/element consistency, face
  validity and well-posedness are all enforced here.

v1 scope: steady heat, 2D rectangle / 3D box (Cartesian), constant conductivity
and constant body source, Dirichlet / Neumann / convection (Robin) BCs,
CG / GMRES / BiCGSTAB with Jacobi or none.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from agent_mfem.dsl.faces import FACES_BY_DIM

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
        description="gmsh only. 'generate' = build a .geo from physics.regions; "
        "'file' = mesh a user-provided .geo/.msh (see geo_file).",
    )
    geo_file: str | None = Field(
        None, description="gmsh+file: path to a user .geo (meshed by gmsh) or .msh (used as-is)."
    )
    msh_file: str = Field(
        "mesh.msh", description="gmsh: path to the .msh the generated C++ loads."
    )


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
        return self


# ----------------------------------------------------------------------------
# physics (material + source + boundary)
# ----------------------------------------------------------------------------


class Material(BaseModel):
    conductivity: float = Field(
        ..., gt=0, description="Isotropic constant conductivity k, W/(m·K)."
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


# Discriminated union: `type` selects constant vs gaussian.
Source = Annotated[Union[ConstantSource, GaussianSource], Field(discriminator="type")]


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
    temperature: float = Field(..., description="Prescribed boundary temperature T_b (°C).")


class NeumannBC(BaseModel):
    type: Literal["neumann"]
    flux: float = Field(
        0.0, description="Prescribed outward heat flux q = -k·∂T/∂n (W/m^2). 0 = adiabatic."
    )


class ConvectionBC(BaseModel):
    type: Literal["convection"]
    h: float = Field(..., gt=0, description="Convective coefficient h, W/(m^2·K).")
    t_inf: float = Field(..., description="Ambient temperature T_inf (°C).")


# Discriminated union: `type` selects the BC variant.
BoundaryCondition = Annotated[
    Union[DirichletBC, NeumannBC, ConvectionBC], Field(discriminator="type")
]


class Physics(BaseModel):
    material: Material | None = Field(
        None, description="Single global material (builtin backend). Ignored when regions are set."
    )
    source: Source = Field(default_factory=ConstantSource)
    regions: list[Region] = Field(
        default_factory=list,
        description="Material blocks for the gmsh backend; each carries its own k and source. "
        "When non-empty, supersedes the global material/source.",
    )
    initial_temperature: float | None = Field(
        None, description="Uniform initial temperature T0 (°C). Required for transient_heat."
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
        if isinstance(v, dict) and "type" not in v:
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


class Time(BaseModel):
    """Time-stepping for transient_heat (integrate t ∈ [0, t_end])."""

    t_end: float = Field(..., gt=0, description="End time (s).")
    dt: float = Field(..., gt=0, description="Time step Δt (s). Backward Euler is unconditionally stable.")
    scheme: Literal["backward_euler"] = Field(
        "backward_euler", description="Time integrator (v1: backward_euler)."
    )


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
        if self.problem.type != "transient_heat":
            return self
        if self.numerics.time is None:
            raise ValueError("transient_heat needs numerics.time (t_end, dt)")
        if self.physics.initial_temperature is None:
            raise ValueError("transient_heat needs physics.initial_temperature")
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
