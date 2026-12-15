"""First LangGraph agent: local tools, explicit state, conditional routing."""
import argparse
import json
import time
from pathlib import Path

from agent_graph.workflow import GraphAgent
from agent_tools.task_store import DEFAULT_DB, TaskStore
from agent_tools.task_tools import ApprovalGate, register_task_tools
from task_demo import TASK_PROMPT, confirm_write
from tool_demo import open_runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--tasks-only', action='store_true')
    parser.add_argument('--show-graph', action='store_true', help='Print Mermaid graph and exit.')
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    if args.show_graph:
        from agent_tools.registry import build_registry
        agent = GraphAgent(None, build_registry())
        print(agent.graph.get_graph().draw_mermaid())
        return
    store = TaskStore(args.db)
    with open_runner(args.model, args.context, calculator_only=args.tasks_only) as base:
        gate = register_task_tools(base.registry, store, ApprovalGate(confirm_write))
        agent = GraphAgent(base.client, base.registry, system_prompt=TASK_PROMPT, approval_gate=gate)
        print('\n--- LANGGRAPH AGENT ---')
        print(f'Model: {args.model}\nDatabase: {store.path}')
        print('Tools:', ', '.join(t['function']['name'] for t in base.registry.schemas()))
        print('Each request is independent. Writes require approval. Type exit to quit.\n')
        while True:
            try:
                question = input('You: ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nSession ended.')
                break
            if question.lower() == 'exit':
                break
            if not question:
                continue
            start = time.perf_counter()
            try:
                result = agent.run(question)
                print('\n--- GRAPH PATH ---')
                print('START -> ' + ' -> '.join(result['node_path']) + ' -> END')
                print('\n--- TOOL TRACE ---')
                print(json.dumps(result['trace'], indent=2, ensure_ascii=True))
                print('\n--- FINAL ANSWER ---')
                print(result['answer'] or 'No final answer produced.')
                print(f"Status: {result['status']} | Tool calls: {len(result['trace'])} | Outer LLM calls: {result['model_calls']}")
            except (Exception, KeyboardInterrupt) as exc:
                print(f'\nRequest failed or interrupted: {exc}. Previously approved writes may already be committed.')
            print(f'Total latency (including approval): {time.perf_counter() - start:.3f} s\n')


if __name__ == '__main__':
    main()
