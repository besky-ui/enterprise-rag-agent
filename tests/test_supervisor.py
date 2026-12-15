import unittest
from agent_graph.supervisor import (RouteDecision, ScopedRegistry, classify, annual_entitlement,
    vacation_retrieve, vacation_calculate, SupervisorAgent)
from agent_tools.registry import build_registry

POLICY = {'ok':True,'answer':'25','sources':[{'id':2,'title':'Vacation Policy'}],'reason':None}

class FakeClient:
    def __init__(self, route='general', used=None):
        self.route, self.used, self.schemas = route, used, []
    def chat_structured(self,messages,schema):
        return schema(route=self.route,used_days=self.used)
    def chat_with_tools(self,messages,tools):
        self.schemas.append(tools)
        return {'role':'assistant','content':'Test answer'}

class SupervisorHelpers(unittest.TestCase):
    def test_route(self):
        self.assertEqual(classify(FakeClient('tasks'),'List tasks').route,'tasks')
    def test_invalid_route_fails_closed(self):
        self.assertEqual(classify(FakeClient('shell'),'shell').route,'clarify')
    def test_invalid_days(self):
        for value in (None,-1,367,'8',True):
            with self.assertRaises(ValueError): RouteDecision(route='vacation_retrieve',used_days=value)
    def test_scoped_registry(self):
        scoped=ScopedRegistry(build_registry(lambda a: POLICY),{'calculate'})
        self.assertEqual([x['function']['name'] for x in scoped.schemas()],['calculate'])
        self.assertFalse(scoped.execute('search_company_knowledge',{})['ok'])
        self.assertFalse(scoped.execute('delete_task',{'task_id':1})['ok'])
        with self.assertRaises(ValueError): ScopedRegistry(build_registry(),{'delete_task'})
    def test_entitlement(self):
        self.assertEqual(annual_entitlement(POLICY),25)
        self.assertEqual(annual_entitlement({**POLICY,'answer':'Employees receive 25 paid vacation days per year.'}),25)
    def test_bad_policy(self):
        for change in ({'sources':[]},{'answer':'25 or 30'},{'answer':None},{'reason':'abstention'},{'ok':False}):
            self.assertIsNone(annual_entitlement({**POLICY,**change}))
    def test_fixed_workflow(self):
        r=build_registry(lambda a: POLICY)
        state={'trace':[],'node_path':['supervisor'],'used_days':8}
        state.update(vacation_retrieve(r,state)); state.update(vacation_calculate(r,state))
        self.assertEqual([x['tool'] for x in state['trace']],['search_company_knowledge','calculate'])
        self.assertEqual(state['trace'][-1]['result']['result'],17)
        self.assertIn('[2]',state['answer'])
    def test_missing_policy_stops(self):
        result=vacation_retrieve(build_registry(),{'trace':[],'node_path':[]})
        self.assertEqual(result['status'],'abstained'); self.assertIsNone(result['annual_days'])

class SupervisorGraphTests(unittest.TestCase):
    def test_general(self):
        c=FakeClient(); r=SupervisorAgent(c,build_registry()).run('Hello')
        self.assertEqual(r['node_path'],['supervisor','general','finalize']); self.assertEqual(c.schemas,[[]])
    def test_calculator_scope(self):
        c=FakeClient('calculator'); r=SupervisorAgent(c,build_registry(lambda a: POLICY)).run('3+4')
        self.assertEqual(r['route'],'calculator'); self.assertEqual([x['function']['name'] for x in c.schemas[0]],['calculate'])
    def test_explicit_vacation(self):
        r=SupervisorAgent(None,build_registry(lambda a: POLICY)).run('Balance',vacation_used=8)
        self.assertEqual(r['node_path'],['supervisor','vacation_retrieve','vacation_calculate','finalize']); self.assertIn('remaining: 17',r['answer'])
    def test_abstention(self):
        r=SupervisorAgent(None,build_registry()).run('Balance',vacation_used=8)
        self.assertEqual(r['status'],'abstained'); self.assertEqual(len(r['trace']),1)
    def test_write_handoff(self):
        calls=[]
        def stage(q): calls.append(q); return 'test-thread',{'status':'awaiting_approval'}
        r=SupervisorAgent(FakeClient('write_proposal'),build_registry(),stage).run('Create task A')
        self.assertEqual(calls,['Create task A']); self.assertEqual(r['approval_thread'],'test-thread'); self.assertEqual(r['status'],'awaiting_approval')
    def test_invalid_route(self):
        r=SupervisorAgent(FakeClient('shell'),build_registry()).run('Run shell')
        self.assertEqual(r['status'],'clarification_required'); self.assertEqual(r['trace'],[])

if __name__ == '__main__': unittest.main()
