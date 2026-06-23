"""Steady-heat DSL: layered typed schema + MFEM C++ renderer.

    from agent_mfem.dsl import SteadyHeatDSL, render

    dsl = SteadyHeatDSL.from_dict(data)   # validates (raises on bad input)
    result = render(dsl)                  # result.code, result.field_map
"""

from agent_mfem.dsl.geo import build_geo
from agent_mfem.dsl.mesh_build import build_mesh
from agent_mfem.dsl.render import RenderResult, render
from agent_mfem.dsl.schema import SteadyHeatDSL

__all__ = ["SteadyHeatDSL", "render", "RenderResult", "build_mesh", "build_geo"]
