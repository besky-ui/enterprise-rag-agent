import json
import tempfile
import unittest
from pathlib import Path

from agent_graph.workflow import GraphAgent
from agent_tools.registry import build_registry
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools


def reply(text):
    return {'role': 'assistant', 'content': text}


def call(name, args):
    return {'function': {'name': name, 'arguments': args}}


def request(*calls):
    return {'role': 'assistant', 'content': '', 'tool_calls': list(calls)}


class FakeClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.messages = []

    def chat_with_tools(self, messages, tools):
        self.messages.append(list(messages))
        return next(self.responses)


class GraphAgentTests(unittest.TestCase):
    def test_direct_reply(self):
        agent = GraphAgent(FakeClient(reply('Hello')), build_registry())
        result = agent.run('Hello')
        self.assertEqual(result['answer'], 'Hello')
        self.assertEqual(result['node_path'], ['model', 'finalize'])
        self.assertEqual(result['trace'], [])

    def test_calculation_roundtrip(self):
        client = FakeClient(request(call('calculate', {'operation': 'multiply', 'a': 3, 'b': 7})), reply('21'))
        result = GraphAgent(client, build_registry()).run('3 times 7')
        self.assertEqual(result['node_path'], ['model', 'tools', 'model', 'finalize'])
        self.assertEqual(result['trace'][0]['result']['result'], 21)
        self.assertEqual(json.loads(client.messages[1][-1]['content'])['result'], 21)
        self.assertEqual(result['model_calls'], 2)

    def test_dependent_tools(self):
        registry = build_registry(lambda args: {'ok': True, 'answer': '25', 'sources': [{'id': 2}]})
        client = FakeClient(request(call('search_company_knowledge', {'question': 'Annual vacation?'})),
                            request(call('calculate', {'operation': 'subtract', 'a': 25, 'b': 8})), reply('17 [2]'))
        result = GraphAgent(client, registry).run('Vacation left after 8 days?')
        self.assertEqual([x['tool'] for x in result['trace']], ['search_company_knowledge', 'calculate'])
        self.assertEqual(result['trace'][1]['result']['result'], 17)
        self.assertEqual(result['model_calls'], 3)

    def test_tool_round_limit(self):
        multiply = request(call('calculate', {'operation': 'multiply', 'a': 3, 'b': 7}))
        result = GraphAgent(FakeClient(multiply, multiply), build_registry(), max_rounds=1).run('Calculate')
        self.assertEqual(result['status'], 'tool_limit_reached')
        self.assertEqual(len(result['trace']), 1)
        self.assertIsNone(result['answer'])

    def test_batch_limit_blocks_entire_batch(self):
        calculate = call('calculate', {'operation': 'add', 'a': 1, 'b': 2})
        result = GraphAgent(FakeClient(request(calculate, calculate)), build_registry(), max_tool_calls=1).run('Calculate')
        self.assertEqual(result['status'], 'tool_limit_reached')
        self.assertEqual(result['trace'], [])

    def test_unknown_tool(self):
        result = GraphAgent(FakeClient(request(call('shell', {})), reply('Unavailable')), build_registry()).run('Shell')
        self.assertFalse(result['trace'][0]['result']['ok'])

    def test_denied_write_and_gate_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TaskStore(Path(folder) / 'test.sqlite3')
            decisions = iter([False, True])
            gate = ApprovalGate(lambda proposal: next(decisions))
            registry = build_registry()
            register_task_tools(registry, store, gate)
            create = request(call('create_task', {'title': 'Test'}))
            agent = GraphAgent(FakeClient(create, reply('Denied'), create, reply('Created')), registry, approval_gate=gate)
            first = agent.run('Create Test')
            self.assertFalse(first['trace'][0]['result']['ok'])
            self.assertEqual(store.list()['tasks'], [])
            second = agent.run('Create Test')
            self.assertTrue(second['trace'][0]['result']['ok'])
            self.assertEqual(store.list()['tasks'][0]['title'], 'Test')

    def test_malformed_batch_does_not_write(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TaskStore(Path(folder) / 'test.sqlite3')
            registry = build_registry()
            gate = register_task_tools(registry, store, ApprovalGate(lambda _: True))
            client = FakeClient(request(call('create_task', {'title': 'Test'}), {}))
            agent = GraphAgent(client, registry, approval_gate=gate)
            with self.assertRaises(RuntimeError):
                agent.run('Create Test')
            self.assertEqual(store.list()['tasks'], [])


if __name__ == '__main__':
    unittest.main()
