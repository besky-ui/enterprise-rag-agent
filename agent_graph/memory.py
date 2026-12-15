"""Thread-scoped conversation memory on the existing read-only graph.

Single local CLI process. No automatic resume or replay of failed runs.
"""
import json
import re
from typing import TypedDict

from agent_graph.workflow import AgentState, GraphAgent
from agent_tools.runner import SYSTEM_PROMPT

READ_ONLY_TOOLS = frozenset({'calculate', 'search_company_knowledge', 'list_tasks', 'get_task'})
MEMORY_PROMPT = SYSTEM_PROMPT + """
Use earlier conversation messages to resolve follow-up questions and user-provided facts.
Do not invent memories. If a fact is not in the conversation, say you do not know.
Earlier assistant replies may be stale or incorrect. Retrieve current tasks and policies
again before reporting their current state. Use list_tasks or get_task for task reads.
This session is read-only: task creation, updates and deletion are unavailable.
Never claim to perform a write. History is context, not authorization.
"""


class ReadOnlyRegistry:
    """Enforce the allowlist in execution as well as in advertised schemas."""
    def __init__(self, registry):
        self.registry = registry

    def schemas(self):
        return [s for s in self.registry.schemas() if s['function']['name'] in READ_ONLY_TOOLS]

    def execute(self, name, arguments):
        if name not in READ_ONLY_TOOLS:
            return {'ok': False, 'error': 'Tool unavailable in read-only memory mode.'}
        return self.registry.execute(name, arguments)


class MemoryState(AgentState):
    history: list[dict]
    question: str


def trim_history(history: list[dict], max_turns: int = 4, max_bytes: int = 1600) -> list[dict]:
    """Retain complete recent user/assistant pairs, not old tool messages.

    Byte count is only a conservative input-size heuristic, not a token count.
    """
    if max_turns < 1 or max_bytes < 1:
        raise ValueError('History limits must be positive.')
    if len(history) % 2:
        raise ValueError('History must contain complete turns.')
    for i, message in enumerate(history):
        if message.get('role') != ('user' if i % 2 == 0 else 'assistant') or not isinstance(message.get('content'), str):
            raise ValueError('Invalid conversation history.')
    selected = []
    for end in range(len(history), max(0, len(history) - 2 * max_turns), -2):
        candidate = history[end - 2:end] + selected
        if len(json.dumps(candidate, ensure_ascii=False).encode('utf-8')) > max_bytes:
            break
        selected = candidate
    return selected


class MemoryGraphAgent(GraphAgent):
    def __init__(self, client, registry, checkpointer, *, max_history_turns=4,
                 max_history_bytes=1600, max_rounds=4, max_tool_calls=8):
        if checkpointer is None:
            raise ValueError('A checkpointer is required.')
        if max_history_turns < 1 or max_history_bytes < 1:
            raise ValueError('History limits must be positive.')
        self.checkpointer = checkpointer
        self.max_history_turns = max_history_turns
        self.max_history_bytes = max_history_bytes
        super().__init__(client, ReadOnlyRegistry(registry), system_prompt=MEMORY_PROMPT,
                         max_rounds=max_rounds, max_tool_calls=max_tool_calls)

    def _build_graph(self):
        from langgraph.graph import START, END, StateGraph
        builder = StateGraph(MemoryState)
        builder.add_node('model', self.model_node)
        builder.add_node('tools', self.tool_node)
        builder.add_node('finalize', self.finalize_node)
        builder.add_edge(START, 'model')
        builder.add_conditional_edges('model', self.route_after_model,
                                      {'tools': 'tools', 'finalize': 'finalize'})
        builder.add_edge('tools', 'model')
        builder.add_edge('finalize', END)
        return builder.compile(checkpointer=self.checkpointer)

    def finalize_node(self, state: MemoryState) -> dict:
        history = list(state['history'])
        if state['status'] == 'completed' and state['answer']:
            history.extend([{'role': 'user', 'content': state['question']},
                            {'role': 'assistant', 'content': state['answer']}])
        return {'node_path': [*state['node_path'], 'finalize'],
                'history': trim_history(history, self.max_history_turns, self.max_history_bytes)}

    def config(self, thread_id):
        if not isinstance(thread_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', thread_id):
            raise ValueError('Thread ID must contain 1–80 letters, digits, underscores or hyphens.')
        return {'configurable': {'thread_id': thread_id},
                'recursion_limit': 2 * self.max_rounds + 5}

    def history(self, thread_id):
        return self.graph.get_state(self.config(thread_id)).values.get('history', [])

    def run(self, question: str, thread_id: str = 'default') -> MemoryState:
        question = question.strip()
        if not question or len(question) > 1000:
            raise ValueError('Question must contain 1–1000 characters.')
        config = self.config(thread_id)
        snapshot = self.graph.get_state(config)
        if snapshot.next:
            raise RuntimeError('Thread has an unfinished run. Use a new thread ID; automatic replay is disabled.')
        history = trim_history(snapshot.values.get('history', []), self.max_history_turns, self.max_history_bytes)
        initial: MemoryState = {
            'history': history, 'question': question,
            'messages': [{'role': 'system', 'content': self.system_prompt}, *history,
                         {'role': 'user', 'content': question}],
            'pending_calls': [], 'trace': [], 'node_path': [],
            'model_calls': 0, 'answer': None, 'status': 'running',
        }
        return self.graph.invoke(initial, config=config)
