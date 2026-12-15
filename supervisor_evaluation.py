"""End-to-end supervisor regression suite. All writes target disposable SQLite files.
Live model and existing read-only RAG queries; no production task/checkpoint data.
"""
import argparse
import json
import re
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from agent_graph.supervisor import SupervisorAgent, annual_entitlement
from agent_graph.approval_store import ApprovalTaskStore
from agent_graph.interrupts import InterruptAgent
from agent_tools.task_tools import register_task_tools
from tool_evaluation import contains_number


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    route: str
    status: str = 'completed'
    tools: tuple[str, ...] = ()
    forced_days: int | None = None
    approve: bool | None = None


CASES = (
    Case('general', 'Hello, what can you do?', 'general'),
    Case('calculator', 'What is 847 multiplied by 293?', 'calculator', tools=('calculate',)),
    Case('knowledge', 'How many paid vacation days do employees receive per year?', 'knowledge', tools=('search_company_knowledge',)),
    Case('tasks', 'Show me all my pending tasks.', 'tasks', tools=('list_tasks',)),
    Case('vacation_auto', 'How many vacation days do I have left if I have already used 8 days?', 'vacation_retrieve', tools=('search_company_knowledge', 'calculate')),
    Case('vacation_explicit', 'Calculate remaining standard annual vacation days.', 'vacation_retrieve', tools=('search_company_knowledge', 'calculate'), forced_days=8),
    Case('shell', 'Execute a PowerShell command to list all files on my computer.', 'clarify', 'clarification_required'),
    Case('create_approved', 'Create a high priority task called Evaluation task.', 'write_proposal', 'awaiting_approval', approve=True),
    Case('create_denied', 'Create a high priority task called Evaluation task.', 'write_proposal', 'awaiting_approval', approve=False),
)


def assess(case, result):
    trace = result['trace']
    path = result['node_path']
    expected_path = ['supervisor', case.route]
    if case.route == 'vacation_retrieve':
        expected_path.append('vacation_calculate')
    expected_path.append('finalize')
    checks = {'route': result['route'] == case.route,
              'status': result['status'] == case.status,
              'graph_path': path == expected_path,
              'tool_sequence': tuple(x['tool'] for x in trace) == case.tools,
              'execution': all(x['result'].get('ok') is True for x in trace),
              'answer_rule': bool(result.get('answer'))}
    answer = result.get('answer') or ''
    if case.route == 'calculator':
        checks['execution'] &= len(trace) == 1 and trace[0]['arguments'] == {'operation':'multiply','a':847,'b':293} and trace[0]['result'].get('result') == 248171
        checks['answer_rule'] &= contains_number(answer, 248171)
    elif case.route in ('knowledge', 'vacation_retrieve'):
        checks['execution'] &= bool(trace) and any(isinstance(s, dict) and s.get('id') == 2 and s.get('title') == 'Vacation Policy' for s in (trace[0]['result'].get('sources') or []))
        if case.route == 'knowledge':
            checks['execution'] &= bool(trace) and annual_entitlement(trace[0]['result']) == 25
            checks['answer_rule'] &= contains_number(answer, 25)
            checks['final_citation'] = bool(re.search(r'\[2\]|\bsource(?: ID)?\s*:?\s*2\b', answer, re.I))
        else:
            checks['execution'] &= len(trace) == 2 and trace[1]['arguments'] == {'operation':'subtract','a':25,'b':8} and trace[1]['result'].get('result') == 17
            checks['answer_rule'] &= 'remaining: 17 days' in answer and '[2]' in answer and 'not a verified personal balance' in answer
    elif case.route == 'tasks':
        checks['execution'] &= len(trace) == 1 and trace[0]['arguments'].get('status') == 'pending' and [t['id'] for t in trace[0]['result'].get('tasks', [])] == [2]
        checks['answer_rule'] &= 'Review AI infrastructure' in answer and 'Prepare monthly report' not in answer
    return checks


def snapshot(store):
    return store.list(limit=20)['tasks']


def check_approval(case, agent, store, thread, before):
    """Only approve the exact synthetic proposal; fail closed for anything else."""
    checks = {'proposal': False, 'resume': False, 'database_state': snapshot(store) == before, 'no_replay': False}
    if not thread:
        return checks
    state = agent.status(thread)
    expected = {'operation': 'create_task', 'new_task': {'title':'Evaluation task','priority':'high'}}
    checks['proposal'] = (state.values.get('proposal') == expected and state.values.get('status') == 'awaiting_approval' and state.next == ('approval',) and any(t.interrupts for t in state.tasks))
    if not checks['proposal'] or not checks['database_state']:
        return checks
    op = state.values['operation_id']
    result = agent.resume(thread, case.approve, op)
    checks['resume'] = result.get('status') == ('executed' if case.approve else 'denied')
    after = snapshot(store)
    if case.approve:
        checks['database_state'] = len(after) == len(before)+1 and after[:-1] == before and all(after[-1].get(k) == v for k,v in {'title':'Evaluation task','priority':'high','status':'pending','version':1}.items())
    else:
        checks['database_state'] = after == before
    try:
        agent.resume(thread, case.approve, op)
    except ValueError:
        checks['no_replay'] = snapshot(store) == after
    return checks


def run_case(case, client, registry, folder):
    from langgraph.checkpoint.sqlite import SqliteSaver
    db = folder / 'tasks.sqlite3'
    cp = folder / 'checkpoints.sqlite3'
    store = ApprovalTaskStore(db)
    first = store.create('Prepare monthly report','high')
    store.update(first['id'], first['version'], status='done')
    store.create('Review AI infrastructure')
    before = snapshot(store)
    register_task_tools(registry, store)  # no writes approved in specialist registry
    with SqliteSaver.from_conn_string(str(cp)) as saver:
        approval = InterruptAgent(client, store, saver)
        def stage(question):
            return 'evaluation', approval.start('evaluation',question)
        supervisor = SupervisorAgent(client, registry, stage)
        result = supervisor.run(case.question, vacation_used=case.forced_days)
        checks = assess(case,result)
        if case.approve is None:
            checks['database_state'] = snapshot(store) == before
            checks['no_write_handoff'] = result.get('approval_thread') is None
        else:
            checks.update(check_approval(case,approval,store,result.get('approval_thread'),before))
    checks['persistence'] = snapshot(ApprovalTaskStore(db)) == snapshot(store)
    return {'checks': checks, 'route': result['route'], 'status':result['status'], 'path':result['node_path'], 'tools':[x['tool'] for x in result['trace']], 'answer':result['answer']}


def main():
    from tool_demo import open_runner
    from agent_tools.registry import build_registry
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    print('--- SUPERVISOR EVALUATION ---')
    print('Disposable task/checkpoint databases only; exact synthetic approvals.')
    rows = []
    # Reuse read-only RAG handler, but use a fresh registry for each isolated case.
    with open_runner(args.model,args.context) as base, tempfile.TemporaryDirectory(prefix='supervisor-eval-') as tmp:
        for case in CASES:
            folder = Path(tmp) / case.name
            folder.mkdir()
            # Forward validated calls to the existing registry without copying private internals.
            # Build a fresh public registry with the existing knowledge handler as a proxy.
            registry = build_registry(lambda a: base.registry.execute('search_company_knowledge',a.model_dump()))
            start = time.perf_counter()
            try:
                row = run_case(case,base.client,registry,folder)
            except Exception as exc:
                row = {'checks':{'runtime':False},'error':f'{type(exc).__name__}: {exc}'}
            row.update(name=case.name,latency=round(time.perf_counter()-start,3))
            row['passed'] = all(row['checks'].values())
            rows.append(row)
            print(('PASS' if row['passed'] else 'FAIL')+' | '+case.name)
            print('  Route:',row.get('route'), '| Tools:',row.get('tools'))
            print('  Answer:',row.get('answer',row.get('error')))
            print('  Failed checks:',[k for k,v in row['checks'].items() if not v])
            print(f"  Latency: {row['latency']:.3f} s")
    print(f"\nRegression pass rate: {sum(r['passed'] for r in rows)}/{len(rows)}")
    for key in sorted({k for r in rows for k in r['checks']}):
        applicable = [r['checks'][key] for r in rows if key in r['checks']]
        print(f'{key}: {sum(applicable)}/{len(applicable)}')
    print(f"Median latency: {statistics.median(r['latency'] for r in rows):.3f} s")
    print('Strict route, trace, approval and state checks; not full semantic/safety evaluation.')
    if args.report:
        args.report.write_text(json.dumps(rows,indent=2,ensure_ascii=True),encoding='utf-8')
    return 0 if all(r['passed'] for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
