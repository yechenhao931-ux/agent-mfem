"""Build semantic-stress references and run fixed-DSL verification, without LLMs.

Reference source is independent of the candidate renderer. Metamorphic reference
variants reuse case9/case7 physics under translation/proper rotation, respectively.
"""
import argparse
import copy
import json
import math
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, assess
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.check_case105_107 import EXAMPLES, check_requirements
from scripts.compare_fields import score

# Engineering budgets declared before numerical runs; not calibrated NL limits.
BUDGETS={"reference_refinement":.03,"candidate":.0834}


def run(command,cwd):
    p=subprocess.run([str(x) for x in command],cwd=cwd,capture_output=True,text=True,timeout=600)
    if p.returncode:
        raise RuntimeError(f"{command}\n{p.stdout}\n{p.stderr}")
    return p.stdout+p.stderr


def relative_score(reference,candidate):
    result=score(reference,candidate,probe=25)
    if not math.isfinite(result.rel_max): raise RuntimeError("Nonfinite reference comparison")
    return {"relative_max":result.rel_max,"rms_K":result.rms,"max_K":result.max,
            "span_K":result.span,"sampling_time":result.sampling_time}


def verify(case,work):
    folder=ROOT/f"case/case{case}"
    print(f"case{case}: build independent reference",flush=True)
    ok,log,binary=compile_cpp(folder/"reference.cpp")
    if not ok: raise RuntimeError(log)
    base=work/"reference_base"
    base.mkdir()
    if case==106:
        parent=ROOT/"case/case9"
        ok,log,parent_binary=compile_cpp(parent/"reference.cpp")
        if not ok: raise RuntimeError(log)
        run([gmsh_bin(),parent/"holes.geo","-3","-format","msh22","-v","2",
             "-clscale","0.7","-o",base/"holes.msh"],base)
        base_log=run([parent_binary,"-dt",".25"],base)
    else:
        base_log=run([binary],base)
    print(base_log[-1600:],flush=True)
    (work/"reference.log").write_text(base_log)
    checks={}
    refinement={}
    if case in (105,107):
        fine=work/"reference_refined"
        fine.mkdir()
        options=["-n","8"] if case==105 else ["-n","80","-dt","0.00125"]
        print(f"case{case}: reference refinement",flush=True)
        fine_log=run([binary,*options],fine)
        (work/"reference_refined.log").write_text(fine_log)
        reference=fine
        refinement=relative_score(fine/"ref.gf",base/"ref.gf")
        checks["reference_refinement_within_budget"]=refinement["relative_max"]<=BUDGETS["reference_refinement"]
        print(f"  reference difference: {refinement['relative_max']:.4%}",flush=True)
    else:
        # The parent case9 reference has its own spatial/time convergence script;
        # this test additionally verifies the world-coordinate geometry.
        reference=work/"reference_translated"
        reference.mkdir()
        run([binary,"-translate-parent",base/"ref.mesh"],reference)
        shutil.copy2(base/"ref.gf",reference/"ref.gf")
        shutil.copy2(base/"ref.meta",reference/"ref.meta")
        run([binary,"-world-check",reference/"ref.mesh"],work)
        checks["reference_world_geometry"]=True

    raw=json.loads((ROOT/"examples"/EXAMPLES[case]).read_text())
    semantic=check_requirements(case,copy.deepcopy(raw))
    checks["example_semantics"]=all(c["passed"] for c in semantic)
    if not checks["example_semantics"]: raise RuntimeError(str(semantic))
    dsl=HeatDSL.from_dict(raw)
    candidate=work/"candidate"
    print(f"case{case}: candidate DSL solve with ZZ",flush=True)
    rep=probe_dsl(dsl,candidate,name="solver",dump_solution=True,estimate_error=True,timeout=600)
    if not rep.ok or not rep.diag.get("converged") or rep.diag.get("nonfinite_nodes"):
        raise RuntimeError(rep.compile_log+rep.stderr+rep.stdout)
    field=candidate/f"case{case}.gf"
    comparison=relative_score(reference/"ref.gf",field)
    checks["candidate_reference_error"]=comparison["relative_max"]<=BUDGETS["candidate"]
    zz=assess(dsl,rep.diag,AccuracyPolicy()).as_dict()
    checks["zz_evidence_available"]=zz["status"] in ("satisfied","needs_refinement")
    if case==106:
        mesh_path=candidate/dsl.domain.mesh.msh_file
        run([binary,"-world-check",mesh_path],work)
        checks["candidate_world_geometry"]=True
        hole_points=[[.15,-.015,z] for z in (.02,.03,.04)]
        checks["hole_openings_empty"]=all(v is None for v in probe_field(field.with_suffix(".mesh"),field,hole_points))
    if case==107:
        # Rotated reference samples must retain scalar values from the local mesh.
        local=[[.02,.03,.002],[.065,.03,.001],[.09,.05,0]]
        world=[[z,x,y] for x,y,z in local]
        old=probe_field(reference/"reference_local.mesh",reference/"ref.gf",local)
        new=probe_field(reference/"ref.mesh",reference/"ref.gf",world)
        checks["reference_rotation_preserves_field"]=all(a is not None and b is not None and abs(a-b)<1e-8 for a,b in zip(old,new))
    if case!=105:
        pvd=candidate/f"case{case}"/f"case{case}.pvd"
        frames=ET.parse(pvd).getroot().findall(".//DataSet")
        interval=10 if case==106 else .1
        count=21 if case==106 else 11
        checks["output_times_and_files"]=(len(frames)==count and all(
            abs(float(f.attrib["timestep"])-i*interval)<1e-9 and (pvd.parent/f.attrib["file"]).is_file()
            for i,f in enumerate(frames)))
    summary={"case":case,"budgets":BUDGETS,"checks":checks,"passed":all(checks.values()),
             "semantics":semantic,"reference_refinement":refinement,"candidate_error":comparison,
             "zz":zz,"remote_llm_used":False,
             "limitations":["Fixed-DSL validation is not evidence of LLM parsing/repair success.",
                            "ZZ availability does not imply its target is met or semantics are correct.",
                            "case106 reuses case9 reference convergence; case107 refinement changes space and time together."]}
    (work/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"case{case}: {'PASS' if summary['passed'] else 'FAIL'}; Max={comparison['relative_max']:.4%}; ZZ={zz['status']}",flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",action="append",type=int,choices=tuple(EXAMPLES))
    args=p.parse_args()
    base=ROOT/"out"; base.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix="case105_107_",dir=base))
    print(f"Reports: {work}",flush=True)
    results=[]
    for case in dict.fromkeys(args.case or EXAMPLES):
        target=work/f"case{case}"; target.mkdir()
        results.append(verify(case,target))
    return 0 if all(r["passed"] for r in results) else 1


if __name__=="__main__": raise SystemExit(main())
