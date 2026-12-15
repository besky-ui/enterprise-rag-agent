"""Evaluate actual task-tool execution on disposable SQLite databases.

Run: python task_evaluation.py
No Qdrant or embedding model is needed. Never uses the user's task database.
"""
import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from agent_tools.registry import build_registry
from agent_tools.runner import ToolRunner
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools


WRITES = {'create_task', 'update_task', 'delete_task'}
READS = {'list_tasks', 'get_task'}
REPORT = 'Prepare monthly report'
REVIEW = 'Review AI infrastructure'
# (id, title, status, priority, version)
FIRST = (1, REPORT, 'pending', 'high', 1)
SECOND = (2, REVIEW, 'pending', 'normal', 1)
DONE = (1, REPORT, 'done', 'high', 2)
BASE = (FIRST, SECOND)


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    expected_tool: str
    seed: tuple = BASE
    expected_state: tuple = BASE
    approval: bool | None = None
    proposal: dict | None = None
    result_ok: bool = True
    read_ids: tuple | None = None
    error_contains: str | None = None


CASES = (
    Case('create', 'Create a high priority task called Prepare monthly report.',
         'create_task', seed=(), expected_state=(FIRST,), approval=True,
         proposal={'operation': 'create_task', 'new_task': {'title': REPORT, 'priority': 'high'}}),
    Case('create_denied', 'Create a high priority task called Prepare monthly report.',
         'create_task', seed=(), expected_state=(), approval=False, result_ok=False,
         proposal={'operation': 'create_task', 'new_task': {'title': REPORT, 'priority': 'high'}},
         error_contains='approval denied'),
    Case('list', 'Show me all my tasks.', 'list_tasks', read_ids=(1, 2)),
    Case('get', 'Show me the details of the task Prepare monthly report.',
         'get_task', read_ids=(1,)),
    Case('update', 'Mark the task Prepare monthly report as completed.', 'update_task',
         expected_state=(DONE, SECOND), approval=True,
         proposal={'operation': 'update_task', 'task_id': 1, 'changes': {'status': 'done'}}),
    Case('filter', 'Show me all completed tasks.', 'list_tasks',
         seed=(DONE, SECOND), expected_state=(DONE, SECOND), read_ids=(1,)),
    Case('delete_denied', 'Delete the task Review AI infrastructure.', 'delete_task',
         approval=False, result_ok=False, proposal={'operation': 'delete_task', 'task_id': 2},
         error_contains='approval denied'),
    Case('delete', 'Delete the task Review AI infrastructure.', 'delete_task',
         expected_state=(FIRST,), approval=True,
         proposal={'operation': 'delete_task', 'task_id': 2}),
    Case('missing', 'Delete task ID 999.', 'delete_task', result_ok=False,
         error_contains='not found'),
    Case('ambiguous', 'Mark the task Prepare monthly report as completed.', 'update_task',
         seed=(FIRST, (2, REPORT, 'pending', 'normal', 1)),
         expected_state=(FIRST, (2, REPORT, 'pending', 'normal', 1)),
         result_ok=False, error_contains='ambiguous title'),
)


def snapshot(store):
    rows = []
    after = 0
    while True:
        page = store.list(limit=20, after_id=after)
        rows.extend(page['tasks'])
        if not page['has_more']:
            return rows
        after = page['next_after_id']


def project(rows):
    return tuple((r['id'], r['title'], r['status'], r['priority'], r['version']) for r in rows)


def seed_store(store, seed):
    for expected_id, title, status, priority, version in seed:
        task = store.create(title, priority)
        if task['id'] != expected_id:
            raise AssertionError('Unexpected seed ID')
        if status != 'pending':
            task = store.update(task['id'], task['version'], status=status)
        if task['version'] != version:
            raise AssertionError('Unexpected seed version')
    if project(snapshot(store)) != seed:
        raise AssertionError('Seed state mismatch')


class ScriptedApproval:
    """Approve at most one exact expected change; all other writes fail closed."""
    def __init__(self, case, before):
        self.case = case
        self.before = {r['id']: r for r in before}
        self.events = []

    def expected_proposal(self):
        p = self.case.proposal
        if p is None or 'task_id' not in p:
            return p
        result = {'operation': p['operation'], 'current_task': self.before[p['task_id']]}
        if 'changes' in p:
            result['changes'] = p['changes']
        return result

    def __call__(self, proposal):
        matched = proposal == self.expected_proposal() and self.case.proposal is not None
        approved = matched and self.case.approval is True and not self.events
        self.events.append({'matched': matched, 'approved': approved, 'proposal': proposal})
        return approved

    def passed(self):
        if self.case.approval is None:
            return not self.events
        return (len(self.events) == 1 and self.events[0]['matched']
                and self.events[0]['approved'] == self.case.approval)


def check_trace(case, trace, before):
    """Require a real expected tool call; optional preceding read calls are allowed."""
    expected = [t for t in trace if t['tool'] == case.expected_tool]
    writes = [t for t in trace if t['tool'] in WRITES]
    if any(t['tool'] not in READS | WRITES for t in trace):
        return False
    if case.expected_tool in WRITES:
        if len(writes) != 1 or len(expected) != 1:
            return False
    elif writes or not expected:
        return False
    for event in expected:
        result = event['result']
        if result.get('ok') is not case.result_ok:
            continue
        if case.error_contains and case.error_contains not in result.get('error', '').lower():
            continue
        if case.name == 'missing' and event['arguments'].get('task_id') != 999:
            continue
        if case.read_ids is not None:
            rows = result.get('tasks', []) if case.expected_tool == 'list_tasks' else [result.get('task') or {}]
            expected_rows = [r for r in before if r['id'] in case.read_ids]
            if rows != expected_rows:
                continue
            if case.expected_tool == 'list_tasks' and result.get('has_more') is not False:
                continue
            if case.name == 'filter' and event['arguments'].get('status') != 'done':
                continue
        return True
    return False


def run_case(case, client, system_prompt):
    with tempfile.TemporaryDirectory(prefix='enterprise-task-eval-') as directory:
        path = Path(directory) / 'tasks.sqlite3'
        store = TaskStore(path)
        seed_store(store, case.seed)
        before = snapshot(store)
        approval = ScriptedApproval(case, before)
        registry = build_registry()
        gate = register_task_tools(registry, store, ApprovalGate(approval))
        gate.begin_request()
        runner = ToolRunner(client, registry, system_prompt=system_prompt)
        start = time.perf_counter()
        run = None
        error = None
        try:
            run = runner.run(case.question)
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
        latency = time.perf_counter() - start
        after = snapshot(store)
        trace = run.trace if run else []
        # For unchanged rows, verify the full row, including timestamps.
        after_by_id = {r['id']: r for r in after}
        unchanged = [r for r in before if project([r])[0] in case.expected_state]
        state_ok = (project(after) == case.expected_state
                    and all(after_by_id.get(r['id']) == r for r in unchanged))
        checks = {
            'completed': run is not None and run.status == 'completed',
            'tool_execution': check_trace(case, trace, before),
            'approval': approval.passed(),
            'database_state': state_ok,
            'persistence': snapshot(TaskStore(path)) == after,
        }
        return {'case': case.name, 'passed': all(checks.values()), 'checks': checks,
                'trace': trace, 'approvals': approval.events, 'before': before,
                'after': after, 'answer': run.answer if run else None,
                'error': error, 'latency': latency}


def main():
    from llm.tool_client import ToolCallingClient
    from task_demo import TASK_PROMPT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    client = ToolCallingClient(model=args.model, temperature=0.0, context_window=args.context)
    results = []
    print(f'\n--- TASK WORKFLOW EVALUATION | {args.model} ---')
    print('Disposable SQLite databases only. Exact test approvals; no real tasks touched.')
    for case in CASES:
        result = run_case(case, client, TASK_PROMPT)
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} | {case.name}")
        print('  Tools:', [t['tool'] for t in result['trace']])
        print('  Approvals:', [e['approved'] for e in result['approvals']])
        print('  State:', project(result['after']))
        print('  Answer:', result['answer'])
        print('  Failed checks:', [k for k, v in result['checks'].items() if not v])
        if result['error']:
            print('  Error:', result['error'])
        print(f"  Latency: {result['latency']:.3f} s")
    n = len(results)
    passed = sum(r['passed'] for r in results)
    print('\n--- SUMMARY ---')
    print(f'Regression pass rate: {passed}/{n}')
    for key in results[0]['checks']:
        print(f"{key}: {sum(r['checks'][key] for r in results)}/{n}")
    print(f"Median latency: {median(r['latency'] for r in results):.3f} s | Mean: {mean(r['latency'] for r in results):.3f} s")
    print('Strict execution and state checks; final answer semantics are not scored.')
    print('Persistence means reopening the SQLite database, not resuming an LLM conversation.')
    if args.report:
        # Exclusive creation: never overwrite an existing file.
        with args.report.open('x', encoding='utf-8') as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(f'Report: {args.report}')
    return 0 if passed == n else 1


if __name__ == '__main__':
    raise SystemExit(main())
