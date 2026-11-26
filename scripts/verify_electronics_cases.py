"""Verify cases 108--110 with real MFEM/Gmsh, without invoking an LLM.

Run from any directory. Reports/viewers go into a new out/electronics_* folder.
The hand-written reference solver uses fixed physics and a finer P2 mesh;
geometry definitions are shared, with separate analytic geometry checks.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.mesh_build import build_mesh, gmsh_bin
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp, probe_dsl
from display.paraview_to_html import generate_html
from display.mfem_paraview_viewer import discover_frames, read_frame, scalar_values

EXAMPLES = {
    108: "steady_heat_cpu_chiplets_3d.json",
    109: "steady_heat_stepped_pockets_3d.json",
    110: "steady_heat_finned_sink_3d.json",
}
TITLES = {108: "CPU chiplet package · 30 W", 109: "Stepped blind pockets · 20 W",
          110: "Six-fin heat sink · 30 W"}
# Declared before running. Normalize temperature error by reference rise above
# ambient, not by absolute Celsius. These are demonstration/regression budgets.
BUDGETS = {"reference_max_rise_fraction": .02, "candidate_max_rise_fraction": .05}


def run(command, cwd, log):
    result = subprocess.run([str(x) for x in command], cwd=cwd, text=True,
                            capture_output=True, timeout=600)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Command failed; see {log}\n{result.stdout[-1200:]}\n{result.stderr[-1200:]}")
    return result


def in_box(p, lo, hi):
    return all(a < x < b for x, a, b in zip(p, lo, hi))


def solid(case, p):
    if case == 108:
        return True  # all samples lie inside its outer box
    if case == 109:
        removed = [([.006,.006,.004],[.022,.034,.009]),
                   ([.010,.012,.002],[.018,.028,.009]),
                   ([.028,.008,.003],[.044,.032,.009])]
        return not any(in_box(p, lo, hi) for lo, hi in removed)
    return p[2] < .004 or any(x < p[0] < x+.003 for x in [.002,.010,.018,.026,.034,.042])


def sample_points(case, size):
    points = list(sample_grid(size, 13))
    if case == 108:
        # Explicitly sample thin dies and TIM layers missed by a generic grid.
        points += [(x+.005,y+.005,z) for x,y in [(.006,.006),(.024,.006),(.006,.024),(.024,.024)]
                   for z in [.00225,.0035,.005]]
    elif case == 109:
        points += [(x,y,z) for x,y in [(.014,.020),(.008,.020),(.036,.020)]
                   for z in [.001,.0025,.0035,.005,.0075]]
    else:
        points += [(x,.020,z) for x in [.0035,.0075,.0115,.0155,.0195,.0235,.0275,.0315,.0355,.0395,.0435]
                   for z in [.002,.006,.012,.017]]
    return points


def compare(case, points, reference, candidate):
    a = probe_field(reference.with_suffix(".mesh"), reference, points)
    b = probe_field(candidate.with_suffix(".mesh"), candidate, points)
    expected = [solid(case, p) for p in points]
    if any((x is not None) != keep or (y is not None) != keep
           for x,y,keep in zip(a,b,expected)):
        raise RuntimeError("Sample locations disagree with analytic solid/void geometry")
    pairs = [(x,y) for x,y in zip(a,b) if x is not None]
    if not pairs or not all(math.isfinite(v) for pair in pairs for v in pair):
        raise RuntimeError("Missing/nonfinite comparison data")
    rise = max(x for x,y in pairs)-25
    if rise <= 0:
        raise RuntimeError("No positive reference temperature rise")
    errors = [abs(x-y) for x,y in pairs]
    return {"max_error_K":max(errors), "rms_error_K":math.sqrt(sum(e*e for e in errors)/len(errors)),
            "reference_max_rise_K":rise, "max_rise_fraction":max(errors)/rise,
            "solid_samples":len(pairs), "void_samples":len(points)-len(pairs)}


def export_cpu_slice(field, work):
    """Sample the solved field through die centres; do not paint schematic data."""
    n = 41
    points = [((i+.5)*.04/n,(j+.5)*.04/n,.00225) for j in range(n) for i in range(n)]
    values = probe_field(field.with_suffix(".mesh"),field,points)
    if any(t is None or not math.isfinite(t) for t in values):
        raise RuntimeError("CPU slice has missing/nonfinite samples")
    cells = [(j*n+i,j*n+i+1,(j+1)*n+i+1,(j+1)*n+i)
             for j in range(n-1) for i in range(n-1)]
    def numbers(items):
        return " ".join(str(x) for x in items)
    path = work/"chiplet_slice.vtu"
    path.write_text(f'''<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">{numbers(x for p in points for x in p)}</DataArray></Points>
<Cells><DataArray type="Int32" Name="connectivity" format="ascii">{numbers(x for c in cells for x in c)}</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">{numbers(4*(i+1) for i in range(len(cells)))}</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">{numbers(9 for _ in cells)}</DataArray></Cells>
<PointData Scalars="temperature_C"><DataArray type="Float64" Name="temperature_C" format="ascii">{numbers(values)}</DataArray></PointData>
</Piece></UnstructuredGrid></VTKFile>''')
    generate_html(path,work/"chiplet_slice.html",title="CPU die-centre slice · z = 2.25 mm · temperature (C)",workers=1)


def check_reference_export(folder):
    """Read the PVD -> PVTU -> VTU chain and compare exported values to the GF."""
    pvd = folder/"reference_series"/"reference_series.pvd"
    frames = discover_frames(pvd)
    if len(frames) != 1:
        raise RuntimeError("Expected one steady reference frame")
    frame = read_frame(frames[0])
    values, association = scalar_values(frame,"temperature_C")
    if association != "point" or not len(values) or not all(math.isfinite(t) for t in values):
        raise RuntimeError("Invalid exported reference temperatures")
    indices = sorted({i*(len(values)-1)//36 for i in range(37)})
    temperatures = probe_field(folder/"ref.mesh",folder/"ref.gf",frame.points[indices].tolist())
    if any(t is None for t in temperatures):
        raise RuntimeError("Exported reference points lie outside the solved mesh")
    error = max(abs(t-float(values[i])) for i,t in zip(indices,temperatures))
    if error > 1e-6:
        raise RuntimeError(f"ParaView/GF temperature mismatch: {error} K")
    return {"pvd":str(pvd.relative_to(ROOT)),"points":len(values),
            "cells":frame.cells.n_cells,"checked_points":len(indices),"max_error_K":error}


def verify(case, work):
    raw = json.loads((ROOT/"examples"/EXAMPLES[case]).read_text())
    if case != 108:
        raw["domain"]["mesh"]["geo_file"] = str(ROOT/raw["domain"]["mesh"]["geo_file"])
    dsl = HeatDSL.from_dict(raw)
    (work/"input.json").write_text(json.dumps(raw,indent=2)+"\n")
    candidate = work/"candidate"
    print(f"case{case}: candidate mesh / solve", flush=True)
    rep = probe_dsl(dsl,candidate,name="solver",dump_solution=True,timeout=600)
    (work/"run_report.json").write_text(json.dumps(asdict(rep),indent=2)+"\n")
    if not rep.ok or not rep.diag.get("converged") or rep.diag.get("nonfinite_nodes"):
        raise RuntimeError(f"Candidate failed: {work/'run_report.json'}")
    field = candidate/f"case{case}.gf"
    # Compile the actual per-case entry point used by users. The binary lives
    # next to its source; all solver outputs still go into this unique run.
    source = ROOT/"case"/f"case{case}"/"reference.cpp"
    ok, log, binary = compile_cpp(source)
    (work/"reference_compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    audit = work/"candidate_audit"; audit.mkdir()
    run([binary,"-m",field.with_suffix(".mesh"),"-g",field],audit,audit/"run.log")
    exports = {}
    for level in ["reference", "reference_fine"]:
        folder = work/level; folder.mkdir()
        print(f"case{case}: {level} P2 solve", flush=True)
        if level == "reference":
            mesh = candidate/dsl.domain.mesh.msh_file
        elif case == 108:
            finer = copy.deepcopy(raw)
            finer["domain"]["mesh"]["resolution"] = [36,36,8]
            mesh = build_mesh(HeatDSL.from_dict(finer),folder)
        else:
            mesh = folder/"mesh.msh"
            run([gmsh_bin(),raw["domain"]["mesh"]["geo_file"],"-setnumber","lc",str({109: .00125, 110: .0009}[case]),
                 "-3","-format","msh22","-o",mesh],folder,folder/"mesh.log")
        run([binary,"-m",mesh,"-o","2"],folder,folder/"run.log")
        exports[level] = check_reference_export(folder)
    points = sample_points(case,dsl.domain.size)
    reference = work/"reference_fine"/"ref.gf"
    refinement = compare(case,points,reference,work/"reference"/"ref.gf")
    error = compare(case,points,reference,field)
    checks = {"candidate_solve":True, "analytic_geometry_and_heat_balance":True,
              "reference_paraview_export":True,
              "reference_refinement":refinement["max_rise_fraction"]<=BUDGETS["reference_max_rise_fraction"],
              "candidate_error":error["max_rise_fraction"]<=BUDGETS["candidate_max_rise_fraction"]}
    # A field shifted by +10 K must fail independent convection balance.
    # This checks that the auditor can reject a finite, geometrically valid but
    # physically wrong result. It is not an observed LLM failure.
    text = field.read_text(); header, values = text.split("\n\n",1)
    bad = work/"wrong_temperature.gf"
    bad.write_text(header+"\n\n"+"\n".join(str(float(v)+10) for v in values.split())+"\n")
    rejection = subprocess.run([str(binary),"-m",str(field.with_suffix(".mesh")),"-g",str(bad)],
                               cwd=audit,capture_output=True,text=True,timeout=60)
    checks["wrong_temperature_rejected"] = (rejection.returncode!=0 and "Heat balance failed" in rejection.stderr)
    (work/"negative_control.log").write_text(rejection.stdout+rejection.stderr)
    viewer = work/"result.html"
    generate_html(candidate/f"case{case}",viewer,title=TITLES[case],workers=1)
    feature_points = {
        108: [(x+.005,y+.005,.00225) for x,y in [(.006,.006),(.024,.006),(.006,.024),(.024,.024)]],
        109: [(.014,.020,.0019),(.008,.020,.0039),(.036,.020,.0029)],
        110: [(.025,.020,.002),(.0275,.020,.0179)],
    }[case]
    feature_temperatures = probe_field(field.with_suffix(".mesh"),field,feature_points)
    if any(t is None or not math.isfinite(t) for t in feature_temperatures):
        raise RuntimeError("Feature probe is missing/nonfinite")
    if case == 108:
        export_cpu_slice(field,work)
    audits = {level:json.loads((work/level/"audit.json").read_text())
              for level in ["candidate_audit","reference","reference_fine"]}
    summary = {"case":case,"passed":all(checks.values()),"checks":checks,"budgets":BUDGETS,
               "reference_program":{"entry_source":str(source.relative_to(ROOT)),
                                    "binary":str(binary.relative_to(ROOT)),
                                    "source_sha256":{
                                        str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [source,ROOT/"tools"/"electronics_reference.cpp"]}},
               "candidate":audits["candidate_audit"],"reference":audits["reference"],
               "reference_fine":audits["reference_fine"],"reference_refinement":refinement,
               "candidate_error":error,"viewer":str(viewer),"llm_calls":0,
               "reference_exports":exports,
               "feature_probes":[{"point_m":p,"temperature_C":t}
                                 for p,t in zip(feature_points,feature_temperatures)],
               "limitations":["Fixed DSL only; no natural-language or repair performance claim.",
                              "Reference uses independent assembly but shared CAD definitions and MFEM library.",
                              "Finite sample comparisons and one h-refinement are evidence, not rigorous error bounds.",
                              "Prescribed constant convection; no CFD, radiation, electrical or contact-resistance model."]}
    (work/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"case{case}: {'PASS' if summary['passed'] else 'FAIL'}; reference change={refinement['max_rise_fraction']:.3%}; candidate error={error['max_rise_fraction']:.3%}",flush=True)
    return summary


def save_reference(summary, work):
    """Install only verified fine P2 fields, without replacing different fields."""
    if not summary["passed"]:
        raise RuntimeError("Cannot save a reference from a failed verification")
    case = summary["case"]
    source = work/"reference_fine"
    target = ROOT/"case"/f"case{case}"
    names = ["ref.mesh", "ref.gf", "ref.meta"]
    names += [str(p.relative_to(source)) for p in sorted((source/"reference_series").rglob("*"))
              if p.is_file()]
    for name in names:
        if (target/name).exists() and (target/name).read_bytes() != (source/name).read_bytes():
            raise FileExistsError(f"Existing reference differs; preserved {target/name}")
    points = [p["point_m"] for p in summary["feature_probes"]]
    temperatures = probe_field(source/"ref.mesh",source/"ref.gf",points)
    if any(t is None or not math.isfinite(t) for t in temperatures):
        raise RuntimeError("Reference feature probe is missing/nonfinite")
    for name in names:
        (target/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target/name)
    # Values come from the fine reference, not the candidate probes above.
    values = {"case":case, "method":"H1 P2, refined mesh, independent fixed-physics assembly",
              "source_directory":str(source.relative_to(ROOT)),
              "temperature_unit":"C", "coordinate_unit":"m",
              "audit":summary["reference_fine"],
              "reference_refinement":summary["reference_refinement"],
              "paraview_export":summary["reference_exports"]["reference_fine"],
              "feature_probes":[{"point_m":p,"temperature_C":t} for p,t in zip(points,temperatures)],
              "sha256":{name:hashlib.sha256((target/name).read_bytes()).hexdigest() for name in names},
              "limitations":summary["limitations"]}
    (target/"reference_values.json").write_text(json.dumps(values,indent=2)+"\n")
    print(f"case{case}: reference saved to {target}",flush=True)
    return str(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=int,action="append",choices=list(EXAMPLES))
    parser.add_argument("--save-reference",action="store_true",
                        help="Save verified fine P2 fields, ParaView folder and values into each case directory.")
    args = parser.parse_args()
    (ROOT/"out").mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="electronics_",dir=ROOT/"out"))
    print(f"Reports: {base}",flush=True)
    results = []
    for case in dict.fromkeys(args.case or EXAMPLES):
        work = base/f"case{case}"; work.mkdir()
        try:
            result = verify(case,work)
            if args.save_reference:
                result["saved_reference_directory"] = save_reference(result,work)
            results.append(result)
        except Exception as exc:
            failure = {"case":case,"passed":False,"error":str(exc)}
            (work/"failure.json").write_text(json.dumps(failure,indent=2)+"\n")
            print(f"case{case}: ERROR: {exc}",flush=True)
            results.append(failure)
    (base/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
