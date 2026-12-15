import importlib.util
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from agent_graph.approval_store import ApprovalTaskStore, preview
from agent_graph.interrupts import InterruptAgent


class FakeClient:
    def __init__(self, name='create_task', arguments=None):
        self.name = name
        self.arguments = arguments if arguments is not None else {'title': 'Approval test', 'priority': 'high'}
        self.calls = 0

    def chat_with_tools(self, messages, tools):
        self.calls += 1
        return {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': self.name, 'arguments': self.arguments}}]}


class ApprovalStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ApprovalTaskStore(Path(self.tmp.name) / 'tasks.sqlite3')

    def proposal(self, name='create_task', args=None):
        p, error = preview(self.store, name, args if args is not None else {'title': 'Approval test'})
        self.assertIsNone(error)
        return p

    def test_preview_never_writes(self):
        self.proposal()
        self.assertEqual(self.store.list()['tasks'], [])

    def test_non_boolean_approval_denied(self):
        result = self.store.apply_approved(str(uuid4()), self.proposal(), approved='yes')
        self.assertFalse(result['ok'])
        self.assertEqual(self.store.list()['tasks'], [])

    def test_create_replay_and_collision(self):
        op, p = str(uuid4()), self.proposal()
        first = self.store.apply_approved(op, p, approved=True)
        reopened = ApprovalTaskStore(self.store.path)
        second = reopened.apply_approved(op, p, approved=True)
        self.assertTrue(second['replayed_receipt'])
        self.assertEqual(first['task'], second['task'])
        other = self.proposal(args={'title': 'Different'})
        self.assertFalse(reopened.apply_approved(op, other, approved=True)['ok'])
        self.assertEqual(len(reopened.list()['tasks']), 1)

    def test_stale_update_rejected(self):
        task = self.store.create('Approval test')
        p = self.proposal('update_task', {'title': task['title'], 'status': 'done'})
        self.store.update(task['id'], task['version'], priority='high')
        self.assertFalse(self.store.apply_approved(str(uuid4()), p, approved=True)['ok'])
        self.assertEqual(self.store.get(task['id'])['status'], 'pending')

    def test_update_and_delete_replay(self):
        task = self.store.create('Approval test')
        p = self.proposal('update_task', {'title': task['title'], 'status': 'done'})
        op = str(uuid4())
        self.assertTrue(self.store.apply_approved(op, p, approved=True)['ok'])
        self.assertTrue(self.store.apply_approved(op, p, approved=True)['replayed_receipt'])
        self.assertEqual(self.store.get(task['id'])['version'], 2)
        p = self.proposal('delete_task', {'task_id': task['id']})
        op = str(uuid4())
        self.assertTrue(self.store.apply_approved(op, p, approved=True)['ok'])
        self.assertTrue(self.store.apply_approved(op, p, approved=True)['replayed_receipt'])
        self.assertIsNone(self.store.get(task['id']))

    def test_invalid_and_ambiguous_preview(self):
        self.store.create('Duplicate')
        self.store.create('Duplicate')
        for name, args in [('delete_task', {'title': 'Duplicate'}), ('delete_task', {'task_id': 999}),
                           ('create_task', {'title': 'X', 'approved': True}), ('shell', {})]:
            p, error = preview(self.store, name, args)
            self.assertIsNone(p)
            self.assertTrue(error)
        self.assertEqual(len(self.store.list()['tasks']), 2)


@unittest.skipUnless(importlib.util.find_spec('langgraph'), 'LangGraph not installed')
class InterruptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'tasks.sqlite3'
        self.cp = Path(self.tmp.name) / 'checkpoints.sqlite3'
        self.store = ApprovalTaskStore(self.db)

    def saver(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        return SqliteSaver.from_conn_string(str(self.cp))

    def test_pause_and_resume_after_reopen(self):
        client = FakeClient()
        with self.saver() as saver:
            agent = InterruptAgent(client, self.store, saver)
            agent.start('one', 'Create task Approval test')
            state = agent.status('one')
            self.assertEqual(state.values['status'], 'awaiting_approval')
            self.assertTrue(any(t.interrupts for t in state.tasks))
            op = state.values['operation_id']
            self.assertEqual(self.store.list()['tasks'], [])
        new_client = FakeClient()
        with self.saver() as saver:
            agent = InterruptAgent(new_client, ApprovalTaskStore(self.db), saver)
            agent.resume('one', True, op)
            self.assertEqual(agent.status('one').values['status'], 'executed')
            self.assertEqual(new_client.calls, 0)
            self.assertEqual(len(self.store.list()['tasks']), 1)
            with self.assertRaises(ValueError):
                agent.resume('one', True, op)

    def test_reject_and_no_thread_reuse(self):
        with self.saver() as saver:
            agent = InterruptAgent(FakeClient(), self.store, saver)
            agent.start('one', 'Create task')
            op = agent.status('one').values['operation_id']
            with self.assertRaises(ValueError):
                agent.start('one', 'Another task')
            agent.resume('one', False, op)
            self.assertEqual(agent.status('one').values['status'], 'denied')
            self.assertEqual(self.store.list()['tasks'], [])

    def test_wrong_approval_and_thread_isolation(self):
        with self.saver() as saver:
            agent = InterruptAgent(FakeClient(), self.store, saver)
            agent.start('one', 'Create task')
            agent.start('two', 'Create another task')
            op = agent.status('one').values['operation_id']
            with self.assertRaises(ValueError):
                agent.resume('two', True, op)
            with self.assertRaises(ValueError):
                agent.resume('one', 'yes', op)
            self.assertEqual(self.store.list()['tasks'], [])

    def test_stale_approval_after_pause(self):
        task = self.store.create('Approval test')
        with self.saver() as saver:
            agent = InterruptAgent(FakeClient('update_task', {'title': task['title'], 'status': 'done'}), self.store, saver)
            agent.start('one', 'Complete task')
            op = agent.status('one').values['operation_id']
            self.store.update(task['id'], task['version'], priority='high')
            agent.resume('one', True, op)
            self.assertEqual(agent.status('one').values['status'], 'write_rejected')
            self.assertEqual(self.store.get(task['id'])['status'], 'pending')

    def test_invalid_proposal_no_interrupt(self):
        with self.saver() as saver:
            agent = InterruptAgent(FakeClient('delete_task', {'task_id': 999}), self.store, saver)
            agent.start('one', 'Delete task 999')
            state = agent.status('one')
            self.assertEqual(state.values['status'], 'invalid_proposal')
            self.assertEqual(state.next, ())
            self.assertFalse(any(t.interrupts for t in state.tasks))


if __name__ == '__main__':
    unittest.main()
