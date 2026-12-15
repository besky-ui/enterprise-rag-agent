"""Single-process CLI for a durable task approval workflow."""
import argparse
import json
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from agent_graph.approval_store import ApprovalTaskStore
from agent_graph.interrupts import InterruptAgent
from agent_tools.task_store import DEFAULT_DB
from llm.tool_client import ToolCallingClient

DEFAULT_CHECKPOINT = Path.home() / '.enterprise-rag-agent' / 'approval_checkpoints.sqlite3'


def show(snapshot):
    if not snapshot.values:
        print('Thread not found.')
        return
    state = snapshot.values
    print(json.dumps({k: state.get(k) for k in ('question', 'operation_id', 'database', 'proposal', 'status', 'result')}, indent=2, ensure_ascii=True))
    print('Next nodes:', snapshot.next)
    if any(t.interrupts for t in snapshot.tasks):
        print('PAUSED: awaiting explicit human approval. Process may exit safely.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'status', 'resume'])
    parser.add_argument('--thread', required=True)
    parser.add_argument('--question')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--checkpoint-db', type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.db.resolve() == args.checkpoint_db.resolve():
        parser.error('Use separate databases.')
    if args.action == 'start' and not args.question:
        parser.error('start requires --question.')
    args.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(args.checkpoint_db)) as saver:
        agent = InterruptAgent(ToolCallingClient(model=args.model, context_window=4096), ApprovalTaskStore(args.db), saver)
        if args.action == 'start':
            agent.start(args.thread, args.question)
        elif args.action == 'resume':
            snapshot = agent.status(args.thread)
            if (snapshot.values.get('status') != 'awaiting_approval' or snapshot.next != ('approval',)
                    or not any(t.interrupts for t in snapshot.tasks)):
                raise SystemExit('No pending approval. No action taken.')
            show(snapshot)
            try:
                decision = input('Apply exactly this proposal? Type yes to approve, no to reject: ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                print('\nStill paused. No action taken.')
                return
            if decision not in {'yes', 'no'}:
                print('Still paused. No action taken.')
                return
            agent.resume(args.thread, decision == 'yes', snapshot.values['operation_id'])
        show(agent.status(args.thread))


if __name__ == '__main__':
    main()
