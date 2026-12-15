import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent_tools.registry import build_registry
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools
from agent_tools.runner import ToolRunner


class TaskResolutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TaskStore(Path(temp.name) / 'tasks.sqlite3')
        self.task = self.store.create('Prepare monthly report', 'high')
        self.registry = build_registry()
        self.confirm = Mock(return_value=True)
        register_task_tools(self.registry, self.store, ApprovalGate(self.confirm))

    def test_get_by_title(self):
        result = self.registry.execute('get_task', {'title': 'PREPARE MONTHLY REPORT'})
        self.assertEqual(result['task'], self.task)
        self.confirm.assert_not_called()

    def test_update_by_title_roundtrip(self):
        client = Mock()
        client.chat_with_tools.side_effect = [
            {'role': 'assistant', 'content': '', 'tool_calls': [{'function': {
                'name': 'update_task', 'arguments': {'title': self.task['title'], 'status': 'done'}}}]},
            {'role': 'assistant', 'content': 'Updated.'}
        ]
        run = ToolRunner(client, self.registry).run('Mark the task Prepare monthly report as completed.')
        self.assertTrue(run.trace[0]['result']['ok'])
        self.assertEqual(self.store.get(self.task['id'])['status'], 'done')
        self.assertEqual(self.store.get(self.task['id'])['version'], 2)
        self.assertEqual(self.confirm.call_args.args[0]['current_task']['id'], self.task['id'])
        self.confirm.assert_called_once()

    def test_delete_by_title_denied(self):
        self.confirm.return_value = False
        self.assertFalse(self.registry.execute('delete_task', {'title': self.task['title']})['ok'])
        self.assertEqual(self.store.get(self.task['id']), self.task)

    def test_delete_by_title_approved(self):
        self.assertEqual(self.registry.execute('delete_task', {'title': self.task['title']}),
                         {'ok': True, 'deleted_task_id': self.task['id']})
        self.assertIsNone(self.store.get(self.task['id']))

    def test_ambiguous_title_blocks_write(self):
        duplicate = self.store.create(self.task['title'].upper())
        result = self.registry.execute('update_task', {'title': self.task['title'], 'status': 'done'})
        self.assertFalse(result['ok'])
        self.assertEqual({t['id'] for t in result['matches']}, {self.task['id'], duplicate['id']})
        self.confirm.assert_not_called()
        self.assertEqual(self.store.get(self.task['id'])['status'], 'pending')

    def test_missing_title_or_id_blocks_write(self):
        for selector in ({'title': 'Prepare'}, {'task_id': 123}):
            self.assertFalse(self.registry.execute('delete_task', selector)['ok'])
        self.confirm.assert_not_called()
        self.assertEqual(self.store.get(self.task['id']), self.task)

    def test_exactly_one_selector_required(self):
        for selector in ({}, {'task_id': self.task['id'], 'title': self.task['title']}):
            self.assertFalse(self.registry.execute('delete_task', selector)['ok'])
        self.confirm.assert_not_called()

    def test_unicode_title_lookup(self):
        task = self.store.create('Überprüfung')
        self.assertEqual(self.registry.execute('get_task', {'title': 'ÜBERPRÜFUNG'})['task'], task)


if __name__ == '__main__':
    unittest.main()
