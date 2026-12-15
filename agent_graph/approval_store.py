"""Validated task proposals and atomic, replay-safe execution for local approvals."""
import json
from uuid import UUID

from agent_tools.registry import ToolRegistry
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import (ApprovalGate, register_task_tools, CreateTaskArgs,
                                    UpdateTaskArgs, GetTaskArgs)

WRITE_TOOLS = frozenset({'create_task', 'update_task', 'delete_task'})


def proposal_registry(store):
    """The preview gate can NEVER approve a write."""
    proposals = []

    def capture(proposal):
        proposals.append(proposal)
        return False

    registry = ToolRegistry()
    register_task_tools(registry, store, ApprovalGate(capture))
    return registry, proposals


def preview(store, name, arguments):
    if name not in WRITE_TOOLS or not isinstance(arguments, dict):
        return None, 'Expected one valid task write tool.'
    registry, proposals = proposal_registry(store)
    result = registry.execute(name, arguments)
    if len(proposals) == 1 and result.get('ok') is False:
        return proposals[0], None
    return None, result.get('error', 'No valid proposal produced.')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


class ApprovalTaskStore(TaskStore):
    """Receipt and task mutation are committed together in one SQLite transaction.

    Only call apply_approved after an explicit human decision. Local trusted DB.
    """
    def __init__(self, path):
        super().__init__(path)
        with self._connection() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS approval_receipts (
                operation_id TEXT PRIMARY KEY, proposal TEXT NOT NULL,
                result TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')

    def apply_approved(self, operation_id, proposal, *, approved):
        if approved is not True:
            return {'ok': False, 'error': 'Approval required. No change made.'}
        if str(UUID(operation_id)) != operation_id:
            raise ValueError('Invalid operation ID.')
        encoded = canonical(proposal)
        op = proposal.get('operation')
        if op == 'create_task':
            if set(proposal) != {'operation', 'new_task'}:
                raise ValueError('Invalid create proposal.')
            args = CreateTaskArgs.model_validate(proposal['new_task'])
        elif op in {'update_task', 'delete_task'}:
            expected = {'operation', 'current_task'} | ({'changes'} if op == 'update_task' else set())
            if set(proposal) != expected:
                raise ValueError('Invalid task proposal.')
            target = proposal['current_task']
            args = GetTaskArgs.model_validate({'task_id': target['id']})
            if type(target['version']) is not int or target['version'] < 1:
                raise ValueError('Invalid task version.')
            if op == 'update_task':
                if not set(proposal['changes']) <= {'status', 'priority'}:
                    raise ValueError('Invalid update fields.')
                changes = UpdateTaskArgs.model_validate({'task_id': args.task_id, **proposal['changes']})
        else:
            raise ValueError('Unknown operation.')
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            receipt = conn.execute('SELECT proposal, result FROM approval_receipts WHERE operation_id = ?', (operation_id,)).fetchone()
            if receipt is not None:
                if receipt['proposal'] != encoded:
                    return {'ok': False, 'error': 'Operation ID already bound to another proposal.'}
                return {**json.loads(receipt['result']), 'replayed_receipt': True}
            if op == 'create_task':
                cursor = conn.execute('INSERT INTO tasks(title, priority) VALUES (?, ?)', (args.title, args.priority))
                result = {'ok': True, 'task': dict(conn.execute('SELECT * FROM tasks WHERE id = ?', (cursor.lastrowid,)).fetchone())}
            else:
                row = conn.execute('SELECT * FROM tasks WHERE id = ?', (args.task_id,)).fetchone()
                if row is None or dict(row) != target:
                    result = {'ok': False, 'error': 'Task changed or disappeared since proposal. No change made.'}
                elif op == 'update_task':
                    conn.execute('''UPDATE tasks SET status=COALESCE(?,status), priority=COALESCE(?,priority),
                        version=version+1, updated_at=CURRENT_TIMESTAMP WHERE id=? AND version=?''',
                        (changes.status, changes.priority, args.task_id, target['version']))
                    result = {'ok': True, 'task': dict(conn.execute('SELECT * FROM tasks WHERE id = ?', (args.task_id,)).fetchone())}
                else:
                    conn.execute('DELETE FROM tasks WHERE id=? AND version=?', (args.task_id, target['version']))
                    result = {'ok': True, 'deleted_task_id': args.task_id}
            conn.execute('INSERT INTO approval_receipts(operation_id, proposal, result) VALUES (?,?,?)',
                         (operation_id, encoded, canonical(result)))
            return result
