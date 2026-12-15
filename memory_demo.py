"""Local read-only agent with persistent LangGraph conversation checkpoints."""
import argparse
import json
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from agent_graph.memory import MemoryGraphAgent
from agent_tools.task_store import DEFAULT_DB, TaskStore
from agent_tools.task_tools import register_task_tools
from tool_demo import open_runner

DEFAULT_CHECKPOINT_DB = Path.home() / '.enterprise-rag-agent' / 'checkpoints.sqlite3'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--thread', default='default')
    parser.add_argument('--checkpoint-db', type=Path, default=DEFAULT_CHECKPOINT_DB)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--tasks-only', action='store_true', help='Skip RAG/Qdrant; keep calculator and task reads.')
    parser.add_argument('--calculator-only', action='store_true', help='Skip both RAG and the task database.')
    args = parser.parse_args()
    if args.context < 4096:
        parser.error('--context must be at least 4096 for this memory demo')
    if args.checkpoint_db.resolve() == args.db.resolve():
        parser.error('Use separate checkpoint and task databases.')
    args.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(args.checkpoint_db)) as saver:
        with open_runner(args.model, args.context, calculator_only=args.tasks_only or args.calculator_only) as base:
            if not args.calculator_only:
                register_task_tools(base.registry, TaskStore(args.db))  # default-deny gate, plus execution allowlist
            agent = MemoryGraphAgent(base.client, base.registry, saver)
            print('\n--- PERSISTENT CONVERSATION AGENT ---')
            print(f'Thread: {args.thread}\nCheckpoints: {args.checkpoint_db}')
            print('Tools:', ', '.join(s['function']['name'] for s in agent.registry.schemas()))
            print(f'Previous retained turns: {len(agent.history(args.thread)) // 2}')
            print('Read-only tools. Commands: /history, exit. Use a different --thread for a fresh conversation.\n')
            while True:
                try:
                    question = input('You: ').strip()
                except (EOFError, KeyboardInterrupt):
                    print('\nSession ended.')
                    break
                if question.lower() == 'exit':
                    break
                if question == '/history':
                    print(json.dumps(agent.history(args.thread), indent=2, ensure_ascii=True))
                    continue
                if not question:
                    continue
                started = time.perf_counter()
                try:
                    result = agent.run(question, args.thread)
                    print('\n--- GRAPH PATH ---')
                    print('START -> ' + ' -> '.join(result['node_path']) + ' -> END')
                    print('\n--- TOOL TRACE ---')
                    print(json.dumps(result['trace'], indent=2, ensure_ascii=True))
                    print('\n--- FINAL ANSWER ---')
                    print(result['answer'] or 'No final answer produced.')
                    print(f"Status: {result['status']} | Tool calls: {len(result['trace'])} | Outer LLM calls: {result['model_calls']}")
                    print(f"Retained turns: {len(result['history']) // 2} | Latency: {time.perf_counter() - started:.3f} s\n")
                except (Exception, KeyboardInterrupt) as exc:
                    print(f'\nRequest failed or interrupted: {exc}\n')


if __name__ == '__main__':
    main()
