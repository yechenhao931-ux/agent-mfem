"""Steady-heat DSL: layered typed schema + MFEM C++ renderer.

    from agent_mfem.dsl import SteadyHeatDSL, render

    dsl = SteadyHeatDSL.from_dict(data)   # validates (raises on bad input)
    result = render(dsl)                  # result.code, result.field_map
"""

from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.geo import build_geo
from agent_mfem.dsl.mesh_build import build_mesh
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.render import RenderResult, render
from agent_mfem.dsl.schema import BoxVoid, HeatDSL
from agent_mfem.dsl.time_function import TimeExpression

__all__ = [
    "HeatDSL",
    "FieldExpression",
    "PiecewiseExpression",
    "TimeExpression",
    "BoxVoid",
    "render",
    "RenderResult",
    "build_mesh",
    "build_geo",
    "SanityIssue",
    "SanityReport",
    "sanity_check",
    "check_mesh_anisotropy",
    "check_gaussian_source_resolution",
    "check_slit_surface_resolution",
    "check_moving_slit_step",
]

_SANITY_EXPORTS = {
    "SanityIssue",
    "SanityReport",
    "sanity_check",
    "check_mesh_anisotropy",
    "check_gaussian_source_resolution",
    "check_slit_surface_resolution",
    "check_moving_slit_step",
}


def __getattr__(name: str):
    if name in _SANITY_EXPORTS:
        from agent_mfem.dsl import sanity

        return getattr(sanity, name)
    raise AttributeError(f"module 'agent_mfem.dsl' has no attribute {name!r}")
