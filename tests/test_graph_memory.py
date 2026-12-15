import tempfile
import unittest
from pathlib import Path

from agent_graph.memory import MemoryGraphAgent, ReadOnlyRegistry, trim_history
from agent_tools.registry import build_registry
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools


def reply(text):
    return {'role': 'assistant', 'content': text}


class FakeClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.messages = []

    def chat_with_tools(self, messages, tools):
        self.messages.append(list(messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class MemoryHelpersTests(unittest.TestCase):
    def test_trim_complete_turns(self):
        history = [{'role': role, 'content': str(i)} for i in range(5) for role in ('user', 'assistant')]
        self.assertEqual(trim_history(history, max_turns=2), history[-4:])
        self.assertEqual(trim_history(history, max_bytes=1), [])

    def test_read_only_registry(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TaskStore(Path(folder) / 'tasks.sqlite3')
            registry = build_registry()
            register_task_tools(registry, store, ApprovalGate(lambda _: True))
            wrapped = ReadOnlyRegistry(registry)
            self.assertNotIn('create_task', [s['function']['name'] for s in wrapped.schemas()])
            self.assertFalse(wrapped.execute('create_task', {'title': 'Test'})['ok'])
            self.assertEqual(store.list()['tasks'], [])
            self.assertTrue(wrapped.execute('list_tasks', {})['ok'])


class GraphMemoryTests(unittest.TestCase):
    def setUp(self):
        from langgraph.checkpoint.memory import InMemorySaver
        self.saver = InMemorySaver()

    def test_history_and_reset_counters(self):
        client = FakeClient(reply('Hello Pascal'), reply('Pascal'))
        agent = MemoryGraphAgent(client, build_registry(), self.saver)
        agent.run('My name is Pascal', 'a')
        second = agent.run('What is my name?', 'a')
        self.assertIn({'role': 'user', 'content': 'My name is Pascal'}, client.messages[1])
        self.assertEqual(second['model_calls'], 1)
        self.assertEqual(second['node_path'], ['model', 'finalize'])
        self.assertEqual(len(agent.history('a')), 4)

    def test_thread_isolation(self):
        client = FakeClient(reply('Noted'), reply('Unknown'))
        agent = MemoryGraphAgent(client, build_registry(), self.saver)
        agent.run('My name is Pascal', 'a')
        agent.run('What is my name?', 'b')
        self.assertEqual(len(client.messages[1]), 2)
        self.assertEqual(len(agent.history('a')), 2)
        self.assertEqual(len(agent.history('b')), 2)

    def test_sqlite_reopen(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'checkpoints.sqlite3')
            with SqliteSaver.from_conn_string(path) as saver:
                MemoryGraphAgent(FakeClient(reply('Noted')), build_registry(), saver).run('My name is Pascal', 'a')
            client = FakeClient(reply('Pascal'))
            with SqliteSaver.from_conn_string(path) as saver:
                agent = MemoryGraphAgent(client, build_registry(), saver)
                self.assertEqual(len(agent.history('a')), 2)
                agent.run('What is my name?', 'a')
                self.assertIn({'role': 'user', 'content': 'My name is Pascal'}, client.messages[0])

    def test_model_requested_write_is_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TaskStore(Path(folder) / 'tasks.sqlite3')
            registry = build_registry()
            register_task_tools(registry, store, ApprovalGate(lambda _: True))
            request = {'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'create_task', 'arguments': {'title': 'Test'}}}]}
            agent = MemoryGraphAgent(FakeClient(request, reply('Unavailable')), registry, self.saver)
            result = agent.run('Create Test', 'a')
            self.assertFalse(result['trace'][0]['result']['ok'])
            self.assertEqual(store.list()['tasks'], [])

    def test_failed_run_not_replayed(self):
        client = FakeClient(RuntimeError('failure'), reply('Should not run'))
        agent = MemoryGraphAgent(client, build_registry(), self.saver)
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            agent.run('Hello', 'a')
        with self.assertRaisesRegex(RuntimeError, 'unfinished run'):
            agent.run('Try again', 'a')
        self.assertEqual(len(client.messages), 1)

    def test_history_is_bounded(self):
        agent = MemoryGraphAgent(FakeClient(reply('One'), reply('Two')), build_registry(), self.saver, max_history_turns=1)
        agent.run('First', 'a')
        agent.run('Second', 'a')
        self.assertEqual(agent.history('a'), [{'role': 'user', 'content': 'Second'}, reply('Two')])


if __name__ == '__main__':
    unittest.main()
