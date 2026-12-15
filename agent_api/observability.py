"""Pure ASGI request logging and bounded process-local metrics."""
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from threading import Lock
from time import perf_counter
from uuid import uuid4
from starlette.datastructures import MutableHeaders
from agent_telemetry import RequestTrace, request_trace

LOGGER = logging.getLogger('enterprise.observability')
ENDPOINTS = frozenset({'/health','/v1/query','/v1/tasks','/v1/approvals/{thread}',
                       '/v1/approvals/{thread}/decision','/v1/metrics','/docs','/openapi.json','/redoc','/docs/oauth2-redirect'})


def configure_logging():
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(message)s'))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


class Metrics:
    def __init__(self):
        self.lock = Lock()
        self.requests = 0
        self.total_ms = 0.0
        self.http_status = defaultdict(int)
        self.endpoints = defaultdict(int)
        self.phases = defaultdict(lambda: {'count':0,'total_ms':0.0,'errors':0})
        self.tools = defaultdict(int)
        self.agent_status = defaultdict(int)

    def observe(self, event):
        # Do not retain individual requests, user input, or high-cardinality labels.
        with self.lock:
            self.requests += 1
            self.total_ms += event['duration_ms']
            self.http_status[str(event['http_status'])] += 1
            self.endpoints[event['endpoint']] += 1
            if event['agent_status'] is not None:
                self.agent_status[event['agent_status']] += 1
            for name, stats in event['phases'].items():
                for field in ('count','total_ms','errors'):
                    self.phases[name][field] += stats[field]
            for name, count in event['tools'].items():
                self.tools[name] += count

    def snapshot(self):
        with self.lock:
            return {'scope':'current_process','requests':self.requests,
                    'mean_request_ms':round(self.total_ms/self.requests,3) if self.requests else 0.0,
                    'http_status':dict(self.http_status),'endpoints':dict(self.endpoints),
                    'agent_status':dict(self.agent_status),'tools':dict(self.tools),
                    'phases':{k:{**v,'total_ms':round(v['total_ms'],3),
                                 'mean_ms':round(v['total_ms']/v['count'],3)} for k,v in self.phases.items()}}


class ObservabilityMiddleware:
    def __init__(self, app, metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        trace = RequestTrace(uuid4().hex)
        scope.setdefault('state', {})['request_id'] = trace.request_id
        start = perf_counter()
        status = 500

        async def send_traced(message):
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message['status']
                headers = MutableHeaders(scope=message)
                headers['X-Request-ID'] = trace.request_id
                phases = trace.snapshot()['phases']
                timings = [f'http;dur={(perf_counter()-start)*1000:.3f}']
                timings.extend(f'{name};dur={value["total_ms"]:.3f}' for name,value in sorted(phases.items()))
                headers['Server-Timing'] = ', '.join(timings)
            await send(message)

        with request_trace(trace):
            try:
                await self.app(scope, receive, send_traced)
            finally:
                # The route template is trusted application metadata; never log raw URL or query string.
                endpoint = getattr(scope.get('route'), 'path', None)
                method = scope.get('method')
                event = {'event':'http_request','timestamp':datetime.now(timezone.utc).isoformat(),
                         'request_id':trace.request_id,
                         'method':method if method in ('GET','POST','HEAD','OPTIONS','PUT','DELETE','PATCH') else 'OTHER',
                         'endpoint':endpoint if endpoint in ENDPOINTS else 'unmatched',
                         'http_status':status, 'duration_ms':round((perf_counter()-start)*1000,3),
                         **trace.snapshot()}
                self.metrics.observe(event)
                LOGGER.info(json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(',',':')))
