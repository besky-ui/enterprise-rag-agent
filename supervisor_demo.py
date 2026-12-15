"""Local supervisor: scoped subagents, fixed vacation workflow, durable write proposals."""
import argparse
import json
from uuid import uuid4
from agent_graph.supervisor import SupervisorAgent
from agent_tools.registry import build_registry


def show(result):
    print('Route:',result['route'])
    print('Graph: START -> '+' -> '.join(result['node_path'])+' -> END')
    if result['specialist_path']:
        print('Specialist:', ' -> '.join(result['specialist_path']))
    print('Tool trace:',json.dumps(result['trace'],indent=2,ensure_ascii=True))
    print('Answer:',result['answer'])
    print('Status:',result['status'])
    if result['approval_thread']:
        thread = result['approval_thread']
        print(f'Inspect: python interrupt_demo.py status --thread {thread}')
        if result['status'] == 'awaiting_approval':
            print(f'Review and resume: python interrupt_demo.py resume --thread {thread}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='qwen2.5:7b')
    parser.add_argument('--context',type=int,default=4096)
    parser.add_argument('--show-graph',action='store_true')
    parser.add_argument('--vacation-used',type=int)
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    if args.vacation_used is not None and not 0 <= args.vacation_used <= 366:
        parser.error('--vacation-used must be 0–366')
    if args.show_graph:
        print(SupervisorAgent(None,build_registry()).graph.get_graph().draw_mermaid())
        return
    from langgraph.checkpoint.sqlite import SqliteSaver
    from agent_graph.approval_store import ApprovalTaskStore
    from agent_graph.interrupts import InterruptAgent
    from agent_tools.task_store import DEFAULT_DB
    from agent_tools.task_tools import register_task_tools
    from interrupt_demo import DEFAULT_CHECKPOINT
    from tool_demo import open_runner
    DEFAULT_CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
    store = ApprovalTaskStore(DEFAULT_DB)
    with open_runner(args.model,args.context) as base, SqliteSaver.from_conn_string(str(DEFAULT_CHECKPOINT)) as saver:
        register_task_tools(base.registry,store)  # default-deny gate, also scoped out of specialists
        approvals = InterruptAgent(base.client,store,saver)
        def stage(question):
            thread = 'supervisor-'+uuid4().hex
            return thread, approvals.start(thread,question)
        agent = SupervisorAgent(base.client,base.registry,stage)
        if args.vacation_used is not None:
            show(agent.run('Calculate remaining standard annual vacation days.',vacation_used=args.vacation_used))
            return
        print('--- SUPERVISOR AGENT ---\nEach question is independent. Writes are proposals only. Type exit to quit.')
        while True:
            try:
                question = input('You: ').strip()
                if question.lower() == 'exit': break
                if question: show(agent.run(question))
            except (EOFError,KeyboardInterrupt):
                break
            except (RuntimeError,ValueError) as exc:
                print('Request failed:',exc)

if __name__ == '__main__':
    main()
