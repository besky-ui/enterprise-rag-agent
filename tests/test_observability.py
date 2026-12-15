"""HTTP telemetry and privacy regression tests, without Ollama or LangGraph."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from unittest.mock import Mock
from fastapi.testclient import TestClient
from agent_api.main import create_app
from agent_api.service import NotFound
from agent_api.observability import LOGGER
from agent_telemetry import RequestTrace, request_trace, timed, record_duration, count_tool, record_outcome
from agent_tools.registry import build_registry

KEY = 'not-a-real-key-' + 'x'*32

class ObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.service.approval.side_effect = NotFound("missing")
        self.service.tasks.return_value = {'tasks': [], 'has_more': False, 'next_after_id': None}
        def query(question, days):
            with timed('routing'):
                pass
            build_registry().execute('calculate', {'a':2,'b':3,'operation':'multiply'})
            record_duration('rag_embedding', 0.01)
            return dict(route='calculator',status='completed',answer='private response',node_path=['supervisor','calculator','finalize'],specialist_path=[],approval_thread=None,sources=[],tool_calls=['calculate'],latency_ms=1.0)
        self.service.query.side_effect = query
        @contextmanager
        def factory():
            yield self.service
        self.app = create_app(factory, api_key=KEY, allowed_hosts=('testserver',))
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.headers = {'X-API-Key': KEY}

    def test_correlation_id_and_timings(self):
        with self.assertLogs(LOGGER,level='INFO') as logs:
            r = self.client.post('/v1/query',json={'question':'private prompt'},headers={**self.headers,'X-Request-ID':'fake'})
        self.assertEqual(r.status_code,200)
        event = json.loads(logs.records[-1].getMessage())
        self.assertEqual(event['request_id'],r.headers['X-Request-ID'])
        self.assertRegex(event['request_id'],r'^[a-f0-9]{32}$')
        self.assertIn('routing;dur=',r.headers['Server-Timing'])
        self.assertIn('tool;dur=',r.headers['Server-Timing'])
        self.assertEqual(event['tools'],{'calculate':1})
        self.assertEqual(event['phases']['rag_embedding']['total_ms'],10.0)
        self.assertEqual(event['agent_route'],'calculator')
        self.assertEqual(event['agent_status'],'completed')

    def test_private_payload_and_key_not_logged(self):
        with self.assertLogs(LOGGER,level='INFO') as logs:
            self.client.post('/v1/query',json={'question':'private prompt'},headers=self.headers)
            self.client.get('/v1/approvals/private-thread?secret=private-query',headers=self.headers)
            self.client.get('/private-url?private-query',headers=self.headers)
        text = '\n'.join(record.getMessage() for record in logs.records)
        for secret in (KEY,'private prompt','private response','private-thread','private-query','private-url'):
            self.assertNotIn(secret,text)
        self.assertIn('/v1/approvals/{thread}',text)

    def test_metrics_auth_and_counts(self):
        self.assertEqual(self.client.get('/v1/metrics').status_code,401)
        self.client.post('/v1/query',json={'question':'test'},headers=self.headers)
        snapshot = self.client.get('/v1/metrics',headers=self.headers).json()
        self.assertEqual(snapshot['requests'],2)
        self.assertEqual(snapshot['http_status'],{'401':1,'200':1})
        self.assertEqual(snapshot['tools'],{'calculate':1})
        self.assertEqual(snapshot['phases']['routing']['count'],1)

    def test_validation_and_error_are_correlated(self):
        self.service.query.side_effect = RuntimeError('private exception')
        with self.assertLogs(LOGGER,level='INFO') as logs:
            a = self.client.post('/v1/query',json={'question':''},headers=self.headers)
            b = self.client.post('/v1/query',json={'question':'test'},headers=self.headers)
        self.assertEqual((a.status_code,b.status_code),(422,502))
        events = [json.loads(r.getMessage()) for r in logs.records]
        self.assertEqual([e['request_id'] for e in events],[a.headers['X-Request-ID'],b.headers['X-Request-ID']])
        self.assertEqual(events[1]['phases']['agent_query']['errors'],1)
        self.assertNotIn('private exception',logs.records[-1].getMessage())

    def test_no_cross_request_phase_leakage(self):
        a = self.client.post('/v1/query',json={'question':'test'},headers=self.headers)
        b = self.client.get('/health')
        self.assertNotEqual(a.headers['X-Request-ID'],b.headers['X-Request-ID'])
        self.assertNotIn('routing;',b.headers['Server-Timing'])
        self.assertNotIn('tool;',b.headers['Server-Timing'])

class TraceTests(unittest.TestCase):
    def test_context_isolation_and_reset(self):
        barrier = Barrier(2)
        def work(name):
            t = RequestTrace(name)
            with request_trace(t):
                barrier.wait(timeout=5)
                count_tool(name)
            count_tool('delete_task')
            return t.snapshot()['tools']
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b = pool.map(work,['calculate','list_tasks'])
        self.assertEqual(a,{'calculate':1})
        self.assertEqual(b,{'list_tasks':1})

    def test_untrusted_labels_are_not_recorded(self):
        t = RequestTrace('test')
        with request_trace(t):
            count_tool('private tool name')
            record_outcome('private route','private status')
            record_duration('private phase',1)
        self.assertEqual(t.snapshot(),{'phases':{},'tools':{'other':1},'agent_route':None,'agent_status':None})

    def test_nested_timing_and_exception(self):
        t = RequestTrace('test')
        with request_trace(t):
            with timed('agent_query'):
                with self.assertRaises(ValueError):
                    with timed('routing'):
                        raise ValueError('private')
        p = t.snapshot()['phases']
        self.assertEqual(p['routing']['errors'],1)
        self.assertEqual(p['agent_query']['errors'],0)
        self.assertGreaterEqual(p['agent_query']['total_ms'],p['routing']['total_ms'])
