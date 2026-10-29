"""Formula validation, parser transport and real consistent-mass transient solves."""
import asyncio
import json
import math
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from agent_mfem.agent.intent_parser import _FillSession, SetBoundaryArgs, parse_intent
from agent_mfem.dsl import HeatDSL, TimeExpression, render
from agent_mfem.diagnose import phys_check
from agent_mfem.llm import assistant,ToolCall
from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built,mfem_dir,probe_dsl


def raw_model(dim=2):
    return {'problem':{'type':'transient_heat'},
            'domain':{'dim':dim,'shape':'rectangle' if dim==2 else 'box','size':[1.]*dim,
                      'mesh':{'element':'quad' if dim==2 else 'hex','resolution':[4]*dim}},
            'physics':{'material':{'conductivity':1,'density':2,'specific_heat':3},
                       'initial_temperature':20,'boundary':{'left':{'type':'dirichlet','temperature':20}}},
            'numerics':{'fem':{'order':2},'time':{'t_end':.3,'dt':.1},
                        'solver':{'tol':1e-12,'max_iter':1000}},'output':{'name':'time_test','save_every':1}}


class TimeExpressionTests(unittest.TestCase):
    def test_values_bounds_and_JSON_roundtrip(self):
        expression = TimeExpression(expression='100*sin(pi*t/40)')
        self.assertEqual(expression.bounds(0,32),(0.,100.))
        self.assertAlmostEqual(expression.evaluate(32),58.77852522924732)
        self.assertEqual(TimeExpression.model_validate_json(expression.model_dump_json()),expression)
        self.assertIn('std::sin',expression.to_cpp())
        self.assertEqual(TimeExpression(expression='1/2').evaluate(0),.5)
        self.assertAlmostEqual(TimeExpression(expression='20+5*(1-exp(-t))').evaluate(1),20+5*(1-math.exp(-1)))
        self.assertEqual(TimeExpression(expression='-cos(t)').bounds(0,2*math.pi),(-1.,1.))

    def test_code_and_unsupported_syntax_rejected(self):
        for text in ('__import__("os")','math.sin(t)','t.__class__','[t][0]',
                     't; return 0','sin(t,1)','sin(x=t)','True','1e309','t**2','sqrt(t)','x+t'):
            with self.subTest(expression=text),self.assertRaises(ValidationError):
                TimeExpression(expression=text)

    def test_singular_and_overflowing_horizon_rejected(self):
        for text in ('1/(t-.2)','exp(10000*t)','1e308*t*100'):
            with self.subTest(expression=text),self.assertRaises(ValueError):
                TimeExpression(expression=text).bounds(0,1)

    def test_DSL_validation_and_normalized_roundtrip(self):
        raw = raw_model()
        raw['physics']['boundary']['left']['temperature'] = {'type':'expression','expression':'20+2*t'}
        dsl = HeatDSL.model_validate(raw)
        self.assertEqual(HeatDSL.model_validate(dsl.normalized()),dsl)
        raw['problem']['type'] = 'steady_heat'
        with self.assertRaisesRegex(ValidationError,'requires transient_heat'):
            HeatDSL.model_validate(raw)
        raw['problem']['type'] = 'transient_heat'
        raw['physics']['boundary']['left']['temperature']['expression'] = '1/(t-.2)'
        with self.assertRaisesRegex(ValidationError,'denominator'):
            HeatDSL.model_validate(raw)

    def test_snapshot_contains_plain_JSON_and_tool_schema_exposes_expression(self):
        session = _FillSession(lambda _: '')
        session.set_boundary({'face':'left','type':'dirichlet','temperature':{'expression':'20+2*t'}})
        self.assertEqual(session.state['physics']['boundary']['left']['temperature'],
                         {'type':'expression','expression':'20+2*t'})
        json.dumps(session.state)
        session.snapshot()
        schema = SetBoundaryArgs.model_json_schema()
        self.assertIn('TimeExpression',schema['$defs'])

    def test_physical_envelope_uses_boundary_history(self):
        raw = raw_model()
        raw['physics']['initial_temperature'] = 0
        raw['physics']['boundary']['left']['temperature'] = {'expression':'100*sin(pi*t/40)'}
        raw['numerics']['time'] = {'t_end':32,'dt':.1}
        dsl = HeatDSL.model_validate(raw)
        check = phys_check({'converged':True,'T_min':0,'T_max':80},dsl)
        self.assertTrue(check.ok)
        self.assertEqual(check.expected_bounds,(0.,100.))
        self.assertFalse(phys_check({'converged':True,'T_min':0,'T_max':105},dsl).ok)


class TimeParserTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_driven_parser_preserves_formula(self):
        intent = r'右端温度 \(T_R(t)=100\sin\left(\frac{\pi t}{40}\right)\,{}^\circ\mathrm{C}\)，计算至32秒。'
        class ModelDouble:
            def bind_tools(self,tools): return self
            async def invoke(self,messages):
                if messages[1].content != intent:
                    raise AssertionError('LaTeX intent must reach the model unchanged')
                if not hasattr(self,'called'):
                    self.called=True
                    return assistant(tool_calls=[
                        ToolCall('a','set_fields',{'dim':2,'size':[.1,.01],'conductivity':35,
                                                'density':7200,'specific_heat':440.5}),
                        ToolCall('b','set_transient',{'t_end':32,'dt':.1,'initial_temperature':0}),
                        ToolCall('c','set_boundary',{'face':'left','type':'dirichlet','temperature':0}),
                        ToolCall('d','set_boundary',{'face':'right','type':'dirichlet',
                                                   'temperature':{'type':'expression','expression':'100*sin(pi*t/40)'}})])
                return assistant(tool_calls=[ToolCall('f','finalize',{})])
        parsed = await parse_intent(ModelDouble(),intent)
        self.assertEqual(parsed.dsl.physics.boundary['right'].temperature.expression,'100*sin(pi*t/40)')


@unittest.skipUnless(is_built(mfem_dir()),'MFEM is not built')
class TimeBoundaryRuntimeTests(unittest.TestCase):
    def solve(self,raw,points):
        dsl = HeatDSL.model_validate(raw)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run = probe_dsl(dsl,folder,name='solve',dump_solution=True,estimate_error=True,timeout=60)
            self.assertTrue(run.ok,run.compile_log+run.stderr)
            self.assertTrue(run.diag['converged'])
            self.assertEqual(run.diag['nonfinite_nodes'],0)
            return probe_field(folder/'time_test.mesh',folder/'time_test.gf',points)

    def test_uniform_linear_heating_exactly_reproduced_with_consistent_mass(self):
        for dim in (2,3):
            with self.subTest(dim=dim):
                raw = raw_model(dim)
                faces = ('left','right','bottom','top')+ (('front','back') if dim==3 else ())
                raw['physics']['boundary'] = {face:{'type':'dirichlet','temperature':{'expression':'20+2*t'}} for face in faces}
                raw['physics']['source'] = {'type':'constant','value':12}
                values = self.solve(raw,[[.17]*dim,[.43]*dim,[.81]*dim])
                for value in values:
                    self.assertAlmostEqual(value,20.6,delta=1e-6)

    def test_time_lift_and_dynamic_surface_load_coexist(self):
        raw = raw_model(3)
        raw['domain'].update(size=[.01,.01,.005])
        raw['domain']['mesh']['resolution'] = [4,4,2]
        raw['physics']['material'].update(density=1000,specific_heat=1000)
        raw['numerics']['time'] = {'t_end':.1,'dt':.05}
        raw['physics']['surface_sources'] = [{'type':'slit','face':'top','length':.004,'width':.004,
                                             'center':[.005,.005],'peak_flux':100000,'active_time':[0,.1]}]
        points = [[.005,.005,.0049],[.001,.003,.002]]
        constant = self.solve(raw,points)
        raw['physics']['boundary']['left']['temperature'] = {'expression':'20+0*t'}
        timed = self.solve(raw,points)
        self.assertGreater(timed[0],20.01)
        for a,b in zip(constant,timed):
            self.assertAlmostEqual(a,b,delta=1e-6)


if __name__=='__main__':
    unittest.main()
