"""Request-scoped, metadata-only telemetry. No model inputs or outputs."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from time import perf_counter
import math

PHASES = frozenset({'routing', 'ollama_http', 'tool', 'rag_embedding', 'rag_retrieval', 'rag_generation', 'agent_query', 'approval_resume'})
TOOLS = frozenset({'calculate', 'search_company_knowledge', 'list_tasks', 'get_task', 'create_task', 'update_task', 'delete_task'})
ROUTES = frozenset({'general','calculator','knowledge','tasks','write_proposal','vacation_retrieve','clarify'})
STATUSES = frozenset({'completed','empty_answer','tool_limit_reached','abstained','failed','awaiting_approval','proposal_rejected','write_unavailable','clarification_required','executed','denied','rejected','running'})
_current = ContextVar('request_telemetry', default=None)

class RequestTrace:
    def __init__(self, request_id):
        self.request_id = request_id
        self.lock = Lock()
        self.phases = defaultdict(lambda: {'count': 0, 'total_ms': 0.0, 'errors': 0})
        self.tools = defaultdict(int)
        self.route = None
        self.agent_status = None

    def record(self, name, duration_ms, failed=False):
        if name not in PHASES or not math.isfinite(duration_ms) or duration_ms < 0:
            return
        with self.lock:
            row = self.phases[name]
            row['count'] += 1
            row['total_ms'] += duration_ms
            row['errors'] += int(bool(failed))

    def tool(self, name):
        with self.lock:
            self.tools[name if isinstance(name, str) and name in TOOLS else 'other'] += 1

    def outcome(self, route, status):
        with self.lock:
            self.route = route if isinstance(route, str) and route in ROUTES else None
            self.agent_status = status if isinstance(status, str) and status in STATUSES else None

    def snapshot(self):
        with self.lock:
            return {'phases': {k: {**v,'total_ms': round(v['total_ms'], 3)} for k,v in self.phases.items()},
                    'tools': dict(self.tools), 'agent_route': self.route, 'agent_status': self.agent_status}

@contextmanager
def request_trace(trace):
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)

@contextmanager
def timed(phase):
    trace = _current.get()
    if trace is None:
        yield
        return
    start = perf_counter()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        trace.record(phase, (perf_counter()-start)*1000, failed)


def measure(phase):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with timed(phase):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def record_duration(phase, seconds):
    trace = _current.get()
    if trace is not None:
        trace.record(phase, seconds * 1000)


def count_tool(name):
    trace = _current.get()
    if trace is not None:
        trace.tool(name)


def record_outcome(route, status):
    trace = _current.get()
    if trace is not None:
        trace.outcome(route, status)
