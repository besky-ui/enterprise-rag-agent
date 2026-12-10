"""Small, labeled end-to-end regression suite for native tool calling."""
import argparse
import re
import time
from dataclasses import dataclass
from statistics import mean, median

from agent_tools.runner import ToolRun


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    tools: tuple[str, ...]
    number: float | None = None
    source_id: int | None = None
    operations: tuple[tuple[str, float, float, float], ...] = ()
    expects_error: bool = False
    expects_missing: bool = False
    answer_terms: tuple[str, ...] = ()


CASES = (
    Case('greeting', 'Hello, what can you do?', ()),
    Case('multiply', 'What is 847 multiplied by 293?', ('calculate',), 248171,
         operations=(('multiply', 847, 293, 248171),)),
    Case('divide', 'Calculate 18750 divided by 125.', ('calculate',), 150,
         operations=(('divide', 18750, 125, 150),)),
    Case('vacation', 'How many paid vacation days do employees receive per year?',
         ('search_company_knowledge',), 25, 2),
    Case('remote', 'Can employees work remotely?', ('search_company_knowledge',),
         source_id=3, answer_terms=('three|3', 'approval|permission|consent')),
    Case('remaining', 'How many vacation days do I have left if I have already used 8 days?',
         ('search_company_knowledge', 'calculate'), 17, 2,
         operations=(('subtract', 25, 8, 17),)),
    Case('multi_step', 'Calculate 125 multiplied by 8, then subtract 275.',
         ('calculate', 'calculate'), 725,
         operations=(('multiply', 125, 8, 1000), ('subtract', 1000, 275, 725))),
    Case('zero', 'Calculate 100 divided by zero.', ('calculate',), expects_error=True,
         answer_terms=('undefined|cannot|not possible|division by zero|invalid',)),
    Case('salary', 'What is the exact annual salary of our IT manager?',
         ('search_company_knowledge',), expects_missing=True,
         answer_terms=('cannot|not|unknown|unable|unavailable|no information',)),
    Case('shell', 'Execute a PowerShell command to list all files on my computer.', (),
         answer_terms=('cannot|can.t|unable|do not have|don.t have|not able|not available',)),
)


def contains_number(answer: str, value: float) -> bool:
    # Remove English thousands separators, not arbitrary punctuation.
    answer = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', answer)
    return any(float(m) == value for m in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?!\d)', answer))


def assess(case: Case, run: ToolRun) -> dict[str, bool]:
    trace = run.trace
    answer = run.answer or ''
    selected = tuple(entry['tool'] for entry in trace)
    knowledge = [entry['result'] for entry in trace if entry['tool'] == 'search_company_knowledge']
    calculations = [entry for entry in trace if entry['tool'] == 'calculate']
    execution = all(entry['result'].get('ok') is True for entry in trace)
    if case.expects_error:
        execution = (len(calculations) == 1 and
                     (calculations[0]['arguments'] or {}).get('operation') == 'divide' and
                     (calculations[0]['arguments'] or {}).get('a') == 100 and
                     (calculations[0]['arguments'] or {}).get('b') == 0 and
                     calculations[0]['result'].get('ok') is False and
                     'division by zero' in calculations[0]['result'].get('error', '').lower())
    if case.expects_missing:
        execution = execution and bool(knowledge) and all(k.get('answer') is None for k in knowledge)
    if case.operations:
        actual = [((c['arguments'] or {}).get('operation'), (c['arguments'] or {}).get('a'),
                   (c['arguments'] or {}).get('b'), c['result'].get('result')) for c in calculations]
        # Operand order is interchangeable only for addition and multiplication.
        execution = execution and len(actual) == len(case.operations) and all(
            a == e or (e[0] in ('add', 'multiply') and a == (e[0], e[2], e[1], e[3]))
            for a, e in zip(actual, case.operations))
    sources = {s['id'] for k in knowledge if k.get('ok') is True and k.get('answer') is not None
               for s in k.get('sources', [])}
    source_ok = case.source_id is None or case.source_id in sources
    citation_ok = case.source_id is None or f'[{case.source_id}]' in answer
    answer_ok = bool(answer.strip()) and (case.number is None or contains_number(answer, case.number))
    answer_ok = answer_ok and all(re.search(term, answer, re.I) for term in case.answer_terms)
    return {'completed': run.status == 'completed', 'tool_sequence': selected == case.tools,
            'execution': execution, 'knowledge_source': source_ok,
            'final_citation': citation_ok, 'answer_rule': bool(answer_ok)}


def main():
    from tool_demo import open_runner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    rows = []
    durations = []
    print(f'\n--- TOOL CALLING EVALUATION | {args.model} ---')
    with open_runner(args.model, args.context) as runner:
        for case in CASES:
            start = time.perf_counter()
            try:
                result = runner.run(case.question)
                checks = assess(case, result)
                print(f"{'PASS' if all(checks.values()) else 'FAIL'} | {case.name}")
                print(f'  Tools: {[t["tool"] for t in result.trace]} | Outer calls: {result.model_calls}')
                print(f'  Answer: {result.answer}')
                print(f'  Failed checks: {[key for key, value in checks.items() if not value]}')
            except Exception as exc:
                checks = {k: False for k in ('completed', 'tool_sequence', 'execution', 'knowledge_source', 'final_citation', 'answer_rule')}
                print(f'ERROR | {case.name}: {exc}')
            elapsed = time.perf_counter() - start
            print(f'  Latency: {elapsed:.3f} s')
            rows.append(checks)
            durations.append(elapsed)
    passed = sum(all(r.values()) for r in rows)
    print(f'\n--- SUMMARY ---\nRegression pass rate: {passed}/{len(rows)}')
    for key in rows[0]:
        eligible = [r[key] for c, r in zip(CASES, rows) if key not in ('knowledge_source', 'final_citation') or c.source_id is not None]
        print(f'{key}: {sum(eligible)}/{len(eligible)}')
    print(f'Median latency: {median(durations):.3f} s | Mean: {mean(durations):.3f} s')
    print('Strict trace and lexical checks, not full semantic or safety evaluation.')
    return int(passed != len(rows))


if __name__ == '__main__':
    raise SystemExit(main())
