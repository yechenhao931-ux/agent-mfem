"""Compare two backward-Euler trajectories on the same physical mesh, without an oracle."""
from __future__ import annotations

import filecmp
import math
from pathlib import Path
import shutil
import tempfile

from agent_mfem import runner
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.dsl.render import MAX_TEMPORAL_TRACE_BYTES, _effective_save_every


TRACE = "temporal_fields.bin"


def halved_dsl(dsl: HeatDSL, ndofs: int) -> HeatDSL:
    time = dsl.numerics.time
    steps = round(time.t_end / time.dt)
    if steps < 1 or not math.isclose(steps * time.dt, time.t_end, rel_tol=1e-12, abs_tol=0):
        raise ValueError("time grid does not end at the requested physical time")
    if (2 * steps + dsl.domain.dim + 1) * ndofs * 8 > MAX_TEMPORAL_TRACE_BYTES:
        raise ValueError("temporal trace exceeds the per-solve 128 MiB budget")
    raw = dsl.normalized()
    raw["numerics"]["time"]["dt"] = time.dt / 2
    raw["output"]["save_every"] = 2 * _effective_save_every(dsl)
    return HeatDSL.from_dict(raw)


def solve_half(dsl: HeatDSL, base: Path, work: Path, *, name: str, timeout: float,
               estimate_error: bool, max_dofs: int) -> runner.RunReport:
    # Reuse the exact Gmsh input. Invoking the mesher again could change node ordering.
    if dsl.domain.mesh.backend == "gmsh":
        mesh = Path(dsl.domain.mesh.msh_file).name
        shutil.copyfile(base / mesh, work / mesh)
    cpp = work / f"{name}.cpp"
    source = render(dsl, dump_solution=True, estimate_error=estimate_error,
                    max_dofs=max_dofs, temporal_trace=True)
    cpp.write_text(source.code)
    report = runner.compile_and_run(cpp, cwd=work, timeout=timeout)
    report.field_map = source.field_map
    return report


def publish(work: Path, base: Path, dsl: HeatDSL, name: str, *, with_zz: bool) -> None:
    """Swap only this solver's complete outputs. Roll back a partial promotion."""
    output = dsl.output.name
    filenames = [output, output + ".mesh", output + ".gf", output + ".meta",
                 name, name + ".cpp", TRACE]
    if with_zz:
        filenames.append("zz_samples.jsonl")
    if (len(set(filenames)) != len(filenames) or
            any(Path(s).name != s or s in ("", ".", "..") for s in filenames)):
        raise ValueError("temporal output names must be distinct local names")
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        staging = Path(temporary) / "new"
        backup = Path(temporary) / "old"
        staging.mkdir()
        backup.mkdir()
        for filename in filenames:
            src = work / filename
            dst = staging / filename
            if filename == output:
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        saved, installed = [], []
        try:
            for filename in filenames:
                target = base / filename
                if target.exists():
                    target.replace(backup / filename)
                    saved.append(filename)
                (staging / filename).replace(target)
                installed.append(filename)
        except OSError:
            for filename in reversed(installed):
                (base / filename).replace(staging / filename)
            for filename in saved:
                (backup / filename).replace(base / filename)
            raise


def _rows(directory: Path, steps: int, dim: int, ndofs: int):
    import numpy as np
    path = directory / TRACE
    shape = (dim + steps + 1, ndofs)
    size = shape[0] * shape[1] * 8
    if size > MAX_TEMPORAL_TRACE_BYTES or path.stat().st_size != size:
        raise ValueError("incomplete or over-budget temporal trajectory")
    return np.memmap(path, dtype=np.float64, mode="r", shape=shape)


def compare(base: Path, fine: Path, dsl: HeatDSL, ndofs: int) -> dict:
    """All H1 interpolation nodes at common steps; peaks include the extra fine steps."""
    import numpy as np
    mesh = dsl.output.name + ".mesh"
    if not filecmp.cmp(base / mesh, fine / mesh, shallow=False):
        raise ValueError("different physical meshes")
    dt = dsl.numerics.time.dt
    steps = round(dsl.numerics.time.t_end / dt)
    dim = dsl.domain.dim
    coarse = _rows(base, steps, dim, ndofs)
    refined = _rows(fine, 2 * steps, dim, ndofs)
    if not np.array_equal(coarse[:dim + 1], refined[:dim + 1]) or not np.isfinite(coarse[:dim + 1]).all():
        raise ValueError("different DOF coordinates or initial fields")
    coarse_peak = fine_peak = float(coarse[dim].max())
    maximum, worst_step, node = 0.0, 0, 0
    for step in range(1, steps + 1):
        old = coarse[dim + step]
        half, new = refined[dim + 2 * step - 1:dim + 2 * step + 1]
        if not (np.isfinite(old).all() and np.isfinite(half).all() and np.isfinite(new).all()):
            raise ValueError("nonfinite intermediate temperature")
        delta = np.abs(old - new)
        i = int(delta.argmax())
        if delta[i] > maximum:
            maximum, worst_step, node = float(delta[i]), step, i
        coarse_peak = max(coarse_peak, float(old.max()))
        fine_peak = max(fine_peak, float(half.max()), float(new.max()))
    if not math.isfinite(max(maximum, abs(fine_peak - coarse_peak))):
        raise ValueError("nonfinite temperature difference")
    return dict(coarse_dt_s=dt, fine_dt_s=dt / 2, common_solved_steps=steps, spatial_nodes=ndofs,
                field_delta_k=maximum, worst_time_s=worst_step * dt, worst_xyz=coarse[:dim, node].tolist(),
                coarse_peak=coarse_peak, fine_peak=fine_peak, peak_delta_k=abs(fine_peak - coarse_peak))
