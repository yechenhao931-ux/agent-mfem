"""Build the .msh for a gmsh-backend DSL by invoking the gmsh CLI.

MFEM 4.8 reads only the legacy **MSH 2.2 ASCII** layout, so we always export
`-format msh22` (gmsh 4.x defaults to msh4.1, which MFEM mis-parses). The gmsh
binary defaults to the macOS app bundle; override with $GMSH_BIN.

generate: write a .geo from physics.regions, then mesh it.
file:     mesh a user-provided .geo, or pass a user .msh straight through.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from agent_mfem.dsl.geo import build_geo
from agent_mfem.dsl.schema import SteadyHeatDSL

_DEFAULT_GMSH = "/Applications/Gmsh.app/Contents/MacOS/gmsh"


def gmsh_bin() -> str:
    return os.environ.get("GMSH_BIN") or (
        _DEFAULT_GMSH if Path(_DEFAULT_GMSH).exists() else shutil.which("gmsh") or "gmsh"
    )


def build_mesh(dsl: SteadyHeatDSL, workdir: str | Path) -> Path:
    """Produce the .msh next to where the generated C++ will run; return its path."""
    mesh = dsl.domain.mesh
    if mesh.backend != "gmsh":
        raise ValueError("build_mesh is only for the gmsh backend")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    msh = workdir / Path(mesh.msh_file).name

    if mesh.geometry == "file":
        src = Path(mesh.geo_file)  # validated non-None by the schema
        if not src.exists():
            raise FileNotFoundError(f"mesh.geo_file not found: {src}")
        if src.suffix == ".msh":
            if src.resolve() != msh.resolve():
                shutil.copyfile(src, msh)
            return msh
        geo_path = src
    else:
        geo_path = workdir / (msh.stem + ".geo")
        geo_path.write_text(build_geo(dsl))

    cmd = [gmsh_bin(), str(geo_path), f"-{dsl.domain.dim}", "-format", "msh22", "-o", str(msh)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not msh.exists():
        raise RuntimeError(f"gmsh failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}")
    return msh
