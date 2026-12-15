"""Adapter from the existing supervisor and approval graph to an application service."""
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import os
import re
from agent_api.config import AgentConfig


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def collected_sources(trace):
    """References returned by successful knowledge calls, not proof of entailment."""
    sources = []
    seen = set()
    for entry in trace:
        if entry.get('tool') != 'search_company_knowledge':
            continue
        result = entry.get('result', {})
        if result.get('ok') is not True or result.get('reason') or not result.get('answer'):
            continue
        for source in result.get('sources', []):
            if not isinstance(source, dict):
                continue
            sid, title = source.get('id'), source.get('title')
            if type(sid) not in (str, int) or not isinstance(title, str) or not title.strip():
                continue
            key = (sid, title)
            if key not in seen:
                seen.add(key)
                sources.append({'id': sid, 'title': title})
    return sources


class AgentService:
    def __init__(self, supervisor, approvals, store):
        self.supervisor, self.approvals, self.store = supervisor, approvals, store

    def query(self, question, vacation_used=None):
        start = perf_counter()
        result = self.supervisor.run(question, vacation_used=vacation_used)
        return {k: result[k] for k in ('route', 'status', 'answer', 'node_path', 'specialist_path', 'approval_thread')} | {
            'sources': (collected_sources(result['trace'])
                        if result['route'] != 'knowledge' or result['status'] == 'completed' else []),
            'tool_calls': [entry['tool'] for entry in result['trace']],
            'latency_ms': round((perf_counter()-start)*1000, 2),
        }

    def tasks(self, status, limit, after_id):
        return self.store.list(status=status, limit=limit, after_id=after_id)

    def approval(self, thread):
        if not re.fullmatch(r'api-[a-f0-9]{32}', thread):
            raise NotFound('API approval not found.')
        snapshot = self.approvals.status(thread)
        if not snapshot.values:
            raise NotFound('API approval not found.')
        state = snapshot.values
        pending = (state['status'] == 'awaiting_approval' and snapshot.next == ('approval',)
                   and any(t.interrupts for t in snapshot.tasks))
        return {k: state.get(k) for k in ('operation_id', 'proposal', 'status', 'result')} | {
            'thread': thread, 'pending': pending,
        }

    def resume(self, thread, operation_id, approved):
        current = self.approval(thread)
        if not current['pending'] or current['operation_id'] != operation_id:
            raise Conflict('No matching pending proposal. No action taken.')
        if type(approved) is not bool:
            raise ValueError('Explicit boolean required.')
        try:
            self.approvals.resume(thread, approved, operation_id)
        except ValueError as exc:
            raise Conflict('Approval could not be resumed. Inspect its current status.') from exc
        return self.approval(thread)


@contextmanager
def open_service():
    # Lazy imports keep HTTP contract tests independent of Ollama and LangGraph.
    from langgraph.checkpoint.sqlite import SqliteSaver
    from agent_graph.approval_store import ApprovalTaskStore
    from agent_graph.interrupts import InterruptAgent
    from agent_graph.supervisor import SupervisorAgent
    from agent_tools.task_store import DEFAULT_DB
    from agent_tools.task_tools import register_task_tools
    from tool_demo import open_runner

    config = AgentConfig.from_env()
    db = Path(os.environ.get('ENTERPRISE_TASK_DB', str(DEFAULT_DB))).expanduser().resolve()
    checkpoints = Path(os.environ.get('ENTERPRISE_API_CHECKPOINT_DB', str(DEFAULT_DB.parent / 'api_approval_checkpoints.sqlite3'))).expanduser().resolve()
    if db == checkpoints:
        raise ValueError('Task and checkpoint databases must differ.')
    checkpoints.parent.mkdir(parents=True, exist_ok=True)
    store = ApprovalTaskStore(db)
    # Separate checkpoint DB avoids resuming existing CLI workflows via the API.
    with open_runner(config.agent_model, config.context, rag_model=config.rag_model,
                     ollama_url=config.ollama_url, qdrant_url=config.qdrant_url) as base, \
            SqliteSaver.from_conn_string(str(checkpoints)) as saver:
        register_task_tools(base.registry, store)  # default deny; specialists read-only
        approvals = InterruptAgent(base.client, store, saver)
        def stage(question):
            thread = 'api-' + uuid4().hex
            return thread, approvals.start(thread, question)
        supervisor = SupervisorAgent(base.client, base.registry, stage)
        yield AgentService(supervisor, approvals, store)
