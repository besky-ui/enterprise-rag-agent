"""HTTP contract tests without external models; service tests use fake graphs."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock
from fastapi.testclient import TestClient
from agent_api.main import create_app
from agent_api.service import AgentService, Conflict, NotFound, collected_sources

KEY = 'test-secret-' + 'x'*32
THREAD = 'api-' + 'a'*32
OP = '12345678-1234-1234-1234-123456789abc'


class APITests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.service.query.return_value = dict(route='knowledge', status='completed', answer='25',
            node_path=['supervisor','knowledge','finalize'], specialist_path=[], approval_thread=None,
            sources=[{'id':2,'title':'Vacation Policy'}], tool_calls=['search_company_knowledge'], latency_ms=1.0)
        self.service.tasks.return_value = {'tasks': [], 'has_more': False, 'next_after_id': None}
        self.service.approval.return_value = {'thread': THREAD, 'operation_id': OP, 'proposal': {'operation':'create_task'}, 'status':'awaiting_approval','result':None,'pending':True}
        self.service.resume.return_value = {**self.service.approval.return_value,'status':'denied','pending':False}
        @contextmanager
        def factory():
            yield self.service
        self.app = create_app(factory, api_key=KEY, allowed_hosts=('testserver',))
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.headers = {'X-API-Key': KEY}

    def test_health_and_openapi(self):
        self.assertEqual(self.client.get('/health').json(), {'status':'alive'})
        self.assertIn('/v1/query', self.client.get('/openapi.json').json()['paths'])

    def test_auth_all_protected(self):
        for method, path, body in [('POST','/v1/query',{'question':'hi'}),('GET','/v1/tasks',None),('GET',f'/v1/approvals/{THREAD}',None),('POST',f'/v1/approvals/{THREAD}/decision',{'operation_id':OP,'approved':True})]:
            self.assertEqual(self.client.request(method,path,json=body).status_code,401)
        self.service.query.assert_not_called()
        self.service.resume.assert_not_called()

    def test_query_and_sources(self):
        r = self.client.post('/v1/query',json={'question':' Vacation? '},headers=self.headers)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['sources'],[{'id':2,'title':'Vacation Policy'}])
        self.service.query.assert_called_once_with('Vacation?',None)

    def test_request_validation(self):
        for body in [{'question':' '},{'question':'x'*1001},{'question':'x','vacation_used':True},{'question':'x','vacation_used':367},{'question':'x','approve':True}]:
            self.assertEqual(self.client.post('/v1/query',json=body,headers=self.headers).status_code,422)
        self.service.query.assert_not_called()

    def test_tasks_pagination(self):
        self.assertEqual(self.client.get('/v1/tasks?status=done&limit=3&after_id=4',headers=self.headers).status_code,200)
        self.service.tasks.assert_called_once_with('done',3,4)
        self.assertEqual(self.client.get('/v1/tasks?limit=21',headers=self.headers).status_code,422)

    def test_approval_read_and_strict_decision(self):
        path = f'/v1/approvals/{THREAD}'
        self.assertTrue(self.client.get(path,headers=self.headers).json()['pending'])
        for body in [{'operation_id':OP,'approved':'yes'},{'operation_id':OP},{'operation_id':'wrong','approved':True},{'operation_id':OP,'approved':False,'proposal':{}}]:
            self.assertEqual(self.client.post(path+'/decision',json=body,headers=self.headers).status_code,422)
        self.service.resume.assert_not_called()
        r = self.client.post(path+'/decision',json={'operation_id':OP,'approved':False},headers=self.headers)
        self.assertEqual(r.json()['status'],'denied')
        self.service.resume.assert_called_once_with(THREAD,OP,False)

    def test_conflict_and_not_found(self):
        self.service.approval.side_effect = NotFound('missing')
        self.assertEqual(self.client.get(f'/v1/approvals/{THREAD}',headers=self.headers).status_code,404)
        self.service.resume.side_effect = Conflict('stale')
        self.assertEqual(self.client.post(f'/v1/approvals/{THREAD}/decision',json={'operation_id':OP,'approved':True},headers=self.headers).status_code,409)

    def test_busy_and_error_redaction(self):
        with self.app.state.lock:
            self.assertEqual(self.client.get('/v1/tasks',headers=self.headers).status_code,503)
        self.service.query.side_effect = RuntimeError('secret local path')
        r = self.client.post('/v1/query',json={'question':'hi'},headers=self.headers)
        self.assertEqual(r.status_code,502)
        self.assertNotIn('secret local path',r.text)
        self.assertEqual(self.client.get('/v1/tasks',headers=self.headers).status_code,200)

    def test_host_guard(self):
        self.assertEqual(self.client.get('/health',headers={'host':'untrusted.example'}).status_code,400)


class ServiceTests(unittest.TestCase):
    def test_sources_only_successful_knowledge(self):
        good = {'tool':'search_company_knowledge','result':{'ok':True,'answer':'25','sources':[{'id':2,'title':'Vacation Policy'}]}}
        bad = {'tool':'search_company_knowledge','result':{'ok':True,'answer':None,'sources':[{'id':3,'title':'Other'}]}}
        self.assertEqual(collected_sources([good,good,bad]),[{'id':2,'title':'Vacation Policy'}])

    def test_resume_requires_matching_pending_operation(self):
        approvals = Mock()
        approvals.status.return_value = SimpleNamespace(values={'operation_id':OP,'status':'awaiting_approval','proposal':{},'result':None},next=('approval',),tasks=[SimpleNamespace(interrupts=[1])])
        service = AgentService(Mock(), approvals, Mock())
        with self.assertRaises(Conflict):
            service.resume(THREAD,'wrong',True)
        with self.assertRaises(NotFound):
            service.resume('supervisor-other',OP,True)
        approvals.resume.assert_not_called()
        service.resume(THREAD,OP,False)
        approvals.resume.assert_called_once_with(THREAD,False,OP)

    def test_completed_proposal_cannot_resume(self):
        approvals = Mock()
        approvals.status.return_value = SimpleNamespace(values={'operation_id':OP,'status':'executed'},next=(),tasks=[])
        service = AgentService(Mock(),approvals,Mock())
        with self.assertRaises(Conflict):
            service.resume(THREAD,OP,True)
        approvals.resume.assert_not_called()
