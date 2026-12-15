import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent_tools.registry import build_registry
from agent_tools.runner import ToolRunner
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools


class TaskToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'tasks.sqlite3'
        self.store = TaskStore(self.path)
        self.registry = build_registry()
        self.confirm = Mock(return_value=True)
        self.gate = register_task_tools(self.registry, self.store, ApprovalGate(self.confirm))

    def create(self, title='Prepare report'):
        return self.registry.execute('create_task', {'title': title})['task']

    def test_persistence(self):
        task = self.create()
        self.assertEqual(TaskStore(self.path).get(task['id']), task)

    def test_read_needs_no_approval(self):
        task = self.create()
        self.confirm.reset_mock()
        self.assertTrue(self.registry.execute('get_task', {'task_id': task['id']})['ok'])
        self.assertEqual(len(self.registry.execute('list_tasks', {})['tasks']), 1)
        self.confirm.assert_not_called()

    def test_create_denied(self):
        self.confirm.return_value = False
        self.assertFalse(self.registry.execute('create_task', {'title': 'Denied'})['ok'])
        self.assertEqual(self.store.list()['tasks'], [])

    def test_default_denial(self):
        registry = build_registry()
        register_task_tools(registry, self.store)
        self.assertFalse(registry.execute('create_task', {'title': 'Denied'})['ok'])
        self.assertEqual(self.store.list()['tasks'], [])

    def test_denial_blocks_until_next_request(self):
        self.confirm.return_value = False
        self.registry.execute('create_task', {'title': 'First'})
        self.confirm.return_value = True
        self.assertFalse(self.registry.execute('create_task', {'title': 'Second'})['ok'])
        self.confirm.assert_called_once()
        self.gate.begin_request()
        self.assertTrue(self.registry.execute('create_task', {'title': 'Third'})['ok'])

    def test_update_and_filter(self):
        task = self.create()
        result = self.registry.execute('update_task', {'task_id': task['id'], 'status': 'done', 'priority': 'high'})
        self.assertTrue(result['ok'])
        self.assertEqual(result['task']['version'], 2)
        self.assertEqual(self.store.list(status='done')['tasks'][0]['priority'], 'high')
        self.assertEqual(self.store.list(status='pending')['tasks'], [])

    def test_delete_requires_approval(self):
        task = self.create()
        self.confirm.return_value = False
        self.assertFalse(self.registry.execute('delete_task', {'task_id': task['id']})['ok'])
        self.assertIsNotNone(self.store.get(task['id']))
        self.gate.begin_request()
        self.confirm.return_value = True
        self.assertTrue(self.registry.execute('delete_task', {'task_id': task['id']})['ok'])
        self.assertIsNone(self.store.get(task['id']))

    def test_invalid_arguments_and_missing_id(self):
        for name, args in [('create_task', {'title': ' '}), ('create_task', {'title': 'x', 'approved': True}),
                           ('update_task', {'task_id': 1}), ('update_task', {'task_id': 1, 'status': 'invalid'}),
                           ('delete_task', {'task_id': 99}), ('list_tasks', {'limit': 99})]:
            self.assertFalse(self.registry.execute(name, args)['ok'])
        self.confirm.assert_not_called()

    def test_stale_approval(self):
        task = self.create()
        def concurrent_change(proposal):
            self.store.update(task['id'], task['version'], priority='high')
            return True
        self.gate.confirm = concurrent_change
        result = self.registry.execute('delete_task', {'task_id': task['id']})
        self.assertFalse(result['ok'])
        self.assertEqual(self.store.get(task['id'])['priority'], 'high')

    def test_sql_injection_is_stored_as_text(self):
        title = "x'); DROP TABLE tasks; --"
        self.assertEqual(self.create(title)['title'], title)
        self.assertEqual(len(self.store.list()['tasks']), 1)

    def test_pagination(self):
        first = self.create('First')
        second = self.create('Second')
        page = self.registry.execute('list_tasks', {'limit': 1})
        self.assertTrue(page['has_more'])
        self.assertEqual(page['next_after_id'], first['id'])
        page = self.registry.execute('list_tasks', {'limit': 1, 'after_id': page['next_after_id']})
        self.assertEqual(page['tasks'][0]['id'], second['id'])
        self.assertFalse(page['has_more'])

    def test_model_cannot_bypass_gate(self):
        client = Mock()
        client.chat_with_tools.side_effect = [
            {'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'create_task', 'arguments': {'title': 'Model proposes task'}}}]},
            {'role': 'assistant', 'content': 'Not created.'}]
        self.confirm.return_value = False
        run = ToolRunner(client, self.registry, system_prompt='Custom prompt').run('Create a task')
        self.assertFalse(run.trace[0]['result']['ok'])
        self.assertEqual(self.store.list()['tasks'], [])
        self.assertEqual(client.chat_with_tools.call_args.args[0][0]['content'], 'Custom prompt')


if __name__ == '__main__':
    unittest.main()
