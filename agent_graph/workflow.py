"""LangGraph orchestration using the existing native Ollama protocol and registry.

One invocation is one conversation. No checkpointer, retries or replay of writes.
The existing registry and ApprovalGate remain the authority for tool execution.
"""
import json
from typing import TypedDict

from agent_tools.runner import SYSTEM_PROMPT
from agent_tools.registry import ToolRegistry


class AgentState(TypedDict):
    messages: list[dict]
    pending_calls: list[dict]
    trace: list[dict]
    node_path: list[str]
    model_calls: int
    answer: str | None
    status: str


class GraphAgent:
    def __init__(self, client, registry: ToolRegistry, *,
                 system_prompt: str = SYSTEM_PROMPT, approval_gate=None,
                 max_rounds: int = 4, max_tool_calls: int = 8):
        if max_rounds < 1 or max_tool_calls < 1:
            raise ValueError('Tool limits must be positive.')
        self.client = client
        self.registry = registry
        self.system_prompt = system_prompt
        self.approval_gate = approval_gate
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls
        self.graph = self._build_graph()

    def _build_graph(self):
        from langgraph.graph import START, END, StateGraph

        builder = StateGraph(AgentState)
        builder.add_node('model', self.model_node)
        builder.add_node('tools', self.tool_node)
        builder.add_node('finalize', self.finalize_node)
        builder.add_edge(START, 'model')
        builder.add_conditional_edges('model', self.route_after_model,
                                      {'tools': 'tools', 'finalize': 'finalize'})
        builder.add_edge('tools', 'model')
        builder.add_edge('finalize', END)
        return builder.compile()

    def model_node(self, state: AgentState) -> dict:
        message = self.client.chat_with_tools(state['messages'], self.registry.schemas())
        if not isinstance(message, dict) or message.get('role') != 'assistant':
            raise RuntimeError('Malformed assistant message.')
        calls = message.get('tool_calls')
        if calls is None:
            calls = []
        if not isinstance(calls, list):
            raise RuntimeError('Malformed tool_calls.')
        model_calls = state['model_calls'] + 1
        update = {'model_calls': model_calls,
                  'node_path': [*state['node_path'], 'model'],
                  'pending_calls': [], 'answer': None}
        if not calls:
            content = message.get('content')
            answer = content.strip() if isinstance(content, str) else ''
            return {**update, 'status': 'completed' if answer else 'empty_answer',
                    'answer': answer or None, 'messages': [*state['messages'], message]}
        if model_calls > self.max_rounds or len(state['trace']) + len(calls) > self.max_tool_calls:
            return {**update, 'status': 'tool_limit_reached'}
        parsed = []
        # Validate all envelopes before any tool in the batch can execute.
        for call in calls:
            function = call.get('function') if isinstance(call, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get('name'), str):
                raise RuntimeError('Malformed function call.')
            arguments = function.get('arguments', {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            parsed.append({'name': function['name'], 'arguments': arguments})
        return {**update, 'status': 'running', 'pending_calls': parsed,
                'messages': [*state['messages'], message]}

    @staticmethod
    def route_after_model(state: AgentState) -> str:
        return 'tools' if state['status'] == 'running' and state['pending_calls'] else 'finalize'

    def tool_node(self, state: AgentState) -> dict:
        messages = list(state['messages'])
        trace = list(state['trace'])
        for call in state['pending_calls']:
            name, arguments = call['name'], call['arguments']
            if not isinstance(arguments, dict):
                result = {'ok': False, 'error': 'Arguments must be a JSON object.'}
            else:
                # The registry validates arguments, allowlists tools and invokes the
                # existing task handlers, which enforce human approval on writes.
                result = self.registry.execute(name, arguments)
            trace.append({'tool': name, 'arguments': arguments, 'result': result})
            messages.append({'role': 'tool', 'tool_name': name,
                             'content': json.dumps(result, ensure_ascii=False, allow_nan=False)})
        return {'messages': messages, 'trace': trace, 'pending_calls': [],
                'node_path': [*state['node_path'], 'tools']}

    @staticmethod
    def finalize_node(state: AgentState) -> dict:
        return {'node_path': [*state['node_path'], 'finalize']}

    def run(self, question: str) -> AgentState:
        question = question.strip()
        if not question or len(question) > 1000:
            raise ValueError('Question must contain 1–1000 characters.')
        if self.approval_gate is not None:
            self.approval_gate.begin_request()
        initial: AgentState = {
            'messages': [{'role': 'system', 'content': self.system_prompt},
                         {'role': 'user', 'content': question}],
            'pending_calls': [], 'trace': [], 'node_path': [],
            'model_calls': 0, 'answer': None, 'status': 'running',
        }
        # One model node + one tools node per round, then model/finalize.
        return self.graph.invoke(initial, config={'recursion_limit': 2 * self.max_rounds + 5})
