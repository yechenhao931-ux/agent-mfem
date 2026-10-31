"""External semantic checks, independent of examples and never sent to the LLM.

Usage: python scripts/check_case105_107.py 105 path/to/healed.json
These checks do not certify an executed mesh or temperature field.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL
from agent_mfem.evaluation import equal

EXAMPLES = {105: "steady_heat_total_power_inclusions_3d.json",
            106: "transient_heat_shifted_holes_3d.json",
            107: "transient_heat_side_slit_3d.json"}
FACES = ("left", "right", "front", "back", "bottom", "top")


def check_requirements(case: int, raw: dict) -> list[dict]:
    if case not in EXAMPLES:
        raise ValueError("Expected case 105, 106 or 107")
    try:
        d = HeatDSL.from_dict(raw).normalized()
    except (ValueError, TypeError, KeyError) as exc:
        return [{"field": "dsl.schema", "passed": False, "message": str(exc)}]
    checks = []
    def check(field, actual, expected):
        checks.append({"field": field, "passed": equal(actual, expected),
                       "actual": actual, "expected": expected})

    domain, physics = d["domain"], d["physics"]
    sizes = {105: [.06,.04,.01], 106: [.2,.1,.02], 107: [.002,.1,.06]}
    origin = [.1,-.05,.02] if case == 106 else [0,0,0]
    check("problem.type", d["problem"]["type"], "steady_heat" if case == 105 else "transient_heat")
    check("domain.dim", domain["dim"], 3)
    check("domain.shape", domain["shape"], "box")
    check("domain.size", domain["size"], sizes[case])
    check("domain.origin", domain["origin"], origin)
    holes = sorted(v["min"]+v["max"] for v in domain.get("voids", []))
    expected_holes = [[.14,-.03,.02,.16,0,.04], [.19,.005,.02,.21,.035,.04],
                      [.24,-.025,.02,.26,.005,.04]] if case == 106 else []
    check("domain.void_boxes", holes, expected_holes)
    check("physics.source", physics["source"], {"type": "constant", "value": 0})
    if case == 105:
        # Names/list order are not physical. Each box must keep its own power;
        # checking only the total would miss swapped 2 W/volume assignments.
        actual = sorted([[r["box"], r["conductivity"], r["source"]]
                         for r in physics["regions"]], key=lambda r: str(r[0]))
        expected = sorted([[None,10,0], [[.01,.01,.004,.02,.02,.006],100,2/(.01*.01*.002)],
                           [[.03,.01,.004,.05,.02,.006],100,2/(.02*.01*.002)]], key=lambda r: str(r[0]))
        check("physics.regions", actual, expected)
        powers = []
        for r in physics["regions"]:
            if r["box"] is not None:
                box = r["box"]
                volume = (box[3]-box[0])*(box[4]-box[1])*(box[5]-box[2])
                powers.append(volume*r["source"])
        check("region_total_powers_W", sorted(powers), [2,2])
    else:
        regions = physics["regions"]
        if regions:
            check("physics.regions.count", len(regions), 1)
            material = regions[0]
            outer = origin + [o+s for o,s in zip(origin,sizes[case])]
            check("physics.region_fills_domain", material["box"] is None or equal(material["box"], outer), True)
            check("physics.region.source", material["source"], 0)
        else:
            material = physics["material"] or {}
        expected = [50,7850,460] if case == 106 else [1.38,2200,740]
        check("physics.material", [material.get(k) for k in ("conductivity","density","specific_heat")], expected)
        check("physics.initial_temperature", physics["initial_temperature"], 20)
    for face in FACES:
        bc = ({"type":"convection","h":100,"t_inf":20} if case == 105 else
              {"type":"dirichlet","temperature":100 if face=="left" else 20}
              if case==106 and face in ("left","right") else {"type":"neumann","flux":0})
        check(f"physics.boundary.{face}", physics["boundary"][face], bc)
    sources = physics["surface_sources"]
    check("physics.surface_sources.count", len(sources), 1 if case==107 else 0)
    if case==107 and sources:
        expected = {"type":"slit","face":"right","peak_flux":10000,"length":.04,"width":.006,
                    "angle_deg":90,"edge_smoothing":.0015,"center":[.02,.03],"velocity":[.06,0],"active_time":[0,.8]}
        for field, value in expected.items():
            actual = sources[0][field]
            if field == "angle_deg":
                actual %= 180  # A rectangular major axis is unoriented.
            check("physics.surface_sources.0."+field, actual, value)
    if case != 105:
        step = d["numerics"]["time"] or {}
        for field,value in {"scheme":"backward_euler", "dt":1 if case==106 else .01,
                            "t_end":200 if case==106 else 1}.items():
            check("numerics.time."+field, step.get(field), value)
        interval = step.get("dt",0) * (d["output"]["save_every"] or 0)
        check("output.interval_seconds", interval, 10 if case==106 else .1)
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=int, choices=tuple(EXAMPLES))
    p.add_argument("dsl", type=Path)
    args=p.parse_args()
    checks=check_requirements(args.case,json.loads(args.dsl.read_text()))
    print(json.dumps({"case":args.case,"passed":all(c["passed"] for c in checks),"checks":checks},indent=2))
    return 0 if all(c["passed"] for c in checks) else 1


if __name__=="__main__":
    raise SystemExit(main())
