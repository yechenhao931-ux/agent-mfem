import json
from pathlib import Path
import unittest

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from scripts.check_case105_107 import EXAMPLES, check_requirements

ROOT=Path(__file__).resolve().parents[1]


def example(case):
    return json.loads((ROOT/"examples"/EXAMPLES[case]).read_text())


class SemanticStressCasesTests(unittest.TestCase):
    def test_examples_and_adaptive_permissions(self):
        for case in EXAMPLES:
            checks=check_requirements(case,example(case))
            self.assertTrue(all(c["passed"] for c in checks), checks)
            policy=constrain_policy(AccuracyPolicy(),(ROOT/f"case/case{case}/prompt.txt").read_text())
            self.assertTrue(policy.allow_mesh_refinement)
            self.assertTrue(policy.allow_order_increase)

    def test_power_density_and_assignment_negatives(self):
        for mutation in ("watts_as_density","same_density","swap_power","background_heats"):
            raw=example(105)
            r=raw["physics"]["regions"]
            if mutation=="watts_as_density": r[1]["source"]=r[2]["source"]=2
            elif mutation=="same_density": r[2]["source"]=r[1]["source"]
            elif mutation=="swap_power": r[1]["source"]*=.5; r[2]["source"]*=1.5  # Total still 4 W.
            else: r[0]["source"]=100
            self.assertFalse(all(c["passed"] for c in check_requirements(105,raw)),mutation)

    def test_world_coordinate_negatives(self):
        for mutation in ("origin","relative_holes","double_shift","size_as_max"):
            raw=example(106)
            if mutation=="origin": raw["domain"]["origin"]=[0,0,0]
            else:
                v=raw["domain"]["voids"][0]
                for field in ("min","max"):
                    if mutation=="relative_holes": v[field]=[x-o for x,o in zip(v[field],[.1,-.05,.02])]
                    elif mutation=="double_shift": v[field]=[x+o for x,o in zip(v[field],[.1,-.05,.02])]
                if mutation=="size_as_max": v["max"]=[.02,.03,.02]
            self.assertFalse(all(c["passed"] for c in check_requirements(106,raw)),mutation)

    def test_side_scan_negatives(self):
        for field,value in (("face","top"),("velocity",[0,.06]),("center",[.03,.02]),
                            ("angle_deg",0),("peak_flux",1),("active_time",[0,1])):
            raw=example(107)
            raw["physics"]["surface_sources"][0][field]=value
            self.assertFalse(all(c["passed"] for c in check_requirements(107,raw)),field)

    def test_names_order_and_free_discretization_are_not_answers(self):
        for case in EXAMPLES:
            raw=example(case)
            raw["numerics"]["fem"]["order"]=2
            raw["domain"]["mesh"]["refine"]=1
            for r in raw["physics"].get("regions",[]): r["name"]+="_renamed"
            raw["physics"].get("regions",[]).reverse()
            for v in raw["domain"].get("voids",[]): v["name"]+="_renamed"
            raw["domain"].get("voids",[]).reverse()
            self.assertTrue(all(c["passed"] for c in check_requirements(case,raw)))


if __name__=="__main__": unittest.main()
