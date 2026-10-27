"""Reference-free, sampled two-grid consistency check for structured heat solves.

This measures a field change, not a certified error bound or independent oracle.
Both fields must satisfy the same algebraic contract before comparison.
"""
from dataclasses import asdict
import math
from pathlib import Path
import time

from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import probe_dsl


def verify_spatial(dsl, coarse: Path, policy, *, name="solver") -> dict:
    from agent_mfem.result_review import check_mesh_scope, evidence_for, save
    started = time.monotonic()
    result = {"status": "unavailable", "passed": False, "limit_K": policy.spatial_max_delta_K,
              "method": "all_axis_two_grid_sampled_difference", "samples_per_axis": 33,
              "scope": "sampled_mesh_consistency_not_true_error_bound"}
    folder = coarse / "spatial_check"
    folder.mkdir()
    try:
        check_mesh_scope(dsl, policy)
        fine = dsl.model_copy(deep=True)
        fine.domain.mesh.resolution = [2*n for n in dsl.domain.mesh.resolution]
        # Same solver, tolerance, iteration budget and physics: no hidden repair.
        save(folder / "dsl.json", fine.normalized())
        run = probe_dsl(fine, folder, name=name, timeout=policy.solve_timeout,
                        dump_solution=True, max_dofs=policy.max_dofs)
        save(folder / "run_report.json", asdict(run))
        (folder / "stdout.log").write_text(run.stdout)
        (folder / "stderr.log").write_text(run.stderr)
        evidence = evidence_for(run, fine, policy)
        save(folder / "evidence.json", evidence)
        result.update(resolution=fine.domain.mesh.resolution, algebraic=evidence)
        if not evidence["algebraic_acceptance"]:
            result["reason"] = "verification_solve_failed_algebraic_contract"
            return result
        points = sample_grid(dsl.domain.size, 33, origin=dsl.domain.origin)
        stem = dsl.output.name
        a = probe_field(coarse/f"{stem}.mesh", coarse/f"{stem}.gf", points, timeout=policy.solve_timeout)
        b = probe_field(folder/f"{stem}.mesh", folder/f"{stem}.gf", points, timeout=policy.solve_timeout)
        if len(a) != len(points) or len(b) != len(points) or any(
                type(v) not in (float, int) or not math.isfinite(v) for v in [*a, *b]):
            raise ValueError("incomplete or nonfinite spatial samples")
        delta = [abs(x-y) for x,y in zip(a,b)]
        result.update(status="measured", max_delta_K=max(delta),
                      rms_delta_K=math.sqrt(sum(v*v for v in delta)/len(delta)), samples=len(delta),
                      passed=max(delta) <= policy.spatial_max_delta_K)
        result["reason"] = "within_limit" if result["passed"] else "field_change_exceeds_limit"
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["seconds"] = time.monotonic()-started
        save(folder / "comparison.json", result)
    return result
