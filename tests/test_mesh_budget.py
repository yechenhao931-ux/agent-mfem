"""Resource guards and full parser/SANITY flow regression, no remote model."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.agent.intent_parser import _FillSession
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import (_sanity_check, _sanity_repair,
                                      _needs_sanity_review, run_from_intent)
from agent_mfem.llm import ToolCall, assistant, to_openai
from agent_mfem.mesh_budget import bounded_resolution, structured_dofs
from agent_mfem.runner import RunReport, compile_and_run
from scripts.repeat_case import _score_run

ROOT = Path(__file__).resolve().parents[1]


def raw():
    return json.loads((ROOT/"examples/transient_heat_side_slit_3d.json").read_text())


def parse_calls():
    source = raw()["physics"]["surface_sources"][0]
    source.pop("type")
    return assistant(tool_calls=[ToolCall(str(i), name, args) for i,(name,args) in enumerate([
        ("set_fields", {"dim":3,"size":[.002,.1,.06],"conductivity":1.38,
                        "density":2200,"specific_heat":740}),
        ("set_transient", {"t_end":1,"dt":.01,"initial_temperature":20,"save_every":10}),
        ("set_slit_surface_source", source), ("finalize", {})])])


class OneParse:
    def __init__(self): self.requests=[]
    def bind_tools(self, tools): return self
    async def invoke(self, messages):
        self.requests.append(copy.deepcopy(to_openai(messages)))
        if len(self.requests)>1: raise AssertionError("Unexpected LLM repair")
        return parse_calls()


class MeshBudgetTests(unittest.TestCase):
    def test_aspect_aware_defaults_preserve_explicit_resolution(self):
        for explicit in (None,[16,16,16]):
            s=_FillSession(lambda _: "")
            fields={"dim":3,"size":[.002,.1,.06],"conductivity":1.38}
            if explicit: fields["resolution"]=explicit
            s.set_fields(fields)
            s.set_boundary({"face":"left","type":"dirichlet","temperature":20})
            _, parsed=s.finalize()
            self.assertEqual(parsed.dsl.domain.mesh.resolution, explicit or [2,16,10])

    def test_cost_bound_includes_order_and_refinement(self):
        r=raw(); r["domain"]["mesh"]["resolution"]=[16,167,100]
        d=HeatDSL.from_dict(r)
        self.assertEqual(structured_dofs(d),288456)
        r["domain"]["mesh"]["resolution"]=[2,16,10]
        d=HeatDSL.from_dict(r)
        limited=bounded_resolution(d,[2,167,100],25000)
        self.assertLessEqual(structured_dofs(d,limited),25000)
        self.assertTrue(all(a<=b<=c for a,b,c in zip([2,16,10],limited,[2,167,100])))
        r["domain"]["mesh"]["refine"]=1
        r["numerics"]["fem"]["order"]=2
        self.assertEqual(structured_dofs(HeatDSL.from_dict(r)),9*65*41)
        r["domain"]["mesh"]["backend"]="gmsh"
        r["physics"]["regions"]=[{"name":"solid", **r["physics"]["material"]}]
        self.assertIsNone(structured_dofs(HeatDSL.from_dict(r)))

    def test_locked_mesh_retains_warning_without_repair(self):
        r=raw(); r["domain"]["mesh"]["resolution"]=[2,16,10]
        s={"dsl":HeatDSL.from_dict(r),"trace":[],"accuracy_policy":AccuracyPolicy(allow_mesh_refinement=False)}
        asyncio.run(_sanity_check(s))
        self.assertTrue(any(i.code.startswith("slit_surface_") for i in s["sanity"].issues))
        self.assertFalse(_needs_sanity_review(s))
        self.assertEqual(s["dsl"].domain.mesh.resolution,[2,16,10])

    def test_full_parse_and_sanity_bound_before_runner(self):
        model=OneParse()
        def runner(dsl, workdir, **kwargs):
            self.assertTrue(kwargs["dump_solution"])
            self.assertLessEqual(structured_dofs(dsl),25000)
            diag={"converged":True,"nonfinite_nodes":0,"T_min":20,"T_max":21,
                  "ndofs":structured_dofs(dsl)}
            return RunReport(True,"done",True,"",0,False,"","",diag)
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.flow.pipeline.runner.probe_dsl",side_effect=runner):
            s=asyncio.run(run_from_intent((ROOT/"case/case107/prompt.txt").read_text(),model,tmp,
                accuracy_policy=AccuracyPolicy(mode="report"),dump_solution=True))
        self.assertEqual(s["status"],"done")
        self.assertEqual(s["dsl"].physics.surface_sources[0].center,[.02,.03])
        self.assertEqual(s["dsl"].numerics.time.dt,.01)
        self.assertIn("200000",model.requests[0][0]["content"])
        self.assertIn("厚度方向",model.requests[0][0]["content"])
        self.assertTrue(s["mesh_budget_history"])
        self.assertTrue(any(i.code.startswith("slit_surface_") for i in s["sanity"].issues))

    def test_llm_mesh_proposal_cannot_bypass_cost_guard(self):
        class HugeMesh:
            def bind_tools(self,tools): return self
            async def invoke(self,messages):
                return assistant(tool_calls=[ToolCall("1","patch_dsl",{
                    "changes":[{"path":"domain.mesh.resolution","value":[16,167,100]}],
                    "rationale":"deliberate oversize test"})])
        r=raw(); r["domain"]["mesh"]["resolution"]=[2,16,10]
        s={"dsl":HeatDSL.from_dict(r),"trace":[],"accuracy_policy":AccuracyPolicy(),
           "repair_policy":"llm_only","llm":HugeMesh()}
        asyncio.run(_sanity_check(s)); asyncio.run(_sanity_repair(s))
        self.assertIsNone(s["sanity_repair"].dsl)
        self.assertIn("budget",s["sanity_repair"].error)

    def test_budget_exit_is_not_successful_solve(self):
        output='===DIAG_BEGIN===\n{"zz_budget_exceeded":true,"ndofs":288456}\n===DIAG_END==='
        with patch("agent_mfem.runner.compile_cpp",return_value=(True,"",Path("solver"))), \
             patch("agent_mfem.runner.run_binary",return_value={"returncode":0,"timed_out":False,"stdout":output,"stderr":""}):
            result=compile_and_run(Path("solver.cpp"))
        self.assertFalse(result.ok)
        self.assertEqual(result.phase,"run")

    def test_budget_exit_is_not_scored_as_missing_flag_or_stale_field(self):
        run={"halt_reason":"accuracy_dof_budget_exhausted","solver_diag":{"ndofs":288456}}
        with patch("scripts.repeat_case.score") as compare:
            with self.assertRaisesRegex(ValueError,"求解前自由度预算超限.*288456"):
                _score_run(Path("case"),Path("workdir"),run)
        compare.assert_not_called()


if __name__=="__main__": unittest.main()
