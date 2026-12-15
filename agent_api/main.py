"""Local single-user REST API. Run one worker on 127.0.0.1 only."""
from contextlib import asynccontextmanager, contextmanager
from threading import Lock
from hmac import compare_digest
from typing import Annotated
import logging
import os

from fastapi import FastAPI, Depends, HTTPException, Query, Request, Security
from fastapi.security import APIKeyHeader
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse
from agent_api.security import SecurityMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from agent_api.schemas import (QueryRequest, QueryResponse, ApprovalDecision,
                               ApprovalResponse, TaskPage, TaskStatus)
from agent_api.service import open_service, NotFound, Conflict
from agent_api.observability import Metrics, ObservabilityMiddleware, configure_logging
from agent_telemetry import record_outcome, timed

logger = logging.getLogger(__name__)
key_header = APIKeyHeader(name='X-API-Key', auto_error=False)


def create_app(service_factory=open_service, *, api_key=None, allowed_hosts=('127.0.0.1', 'localhost'),
               security_options=None):
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        key = api_key if api_key is not None else os.environ.get('ENTERPRISE_API_KEY', '')
        if len(key) < 32 or not key.isascii():
            raise RuntimeError('Set ENTERPRISE_API_KEY to an ASCII secret of at least 32 characters.')
        app.state.api_key = key
        app.state.lock = Lock()
        with service_factory() as service:
            app.state.service = service
            yield

    app = FastAPI(title='Enterprise RAG Agent', version='0.1.0', lifespan=lifespan)
    app.add_middleware(SecurityMiddleware, **(security_options or {}))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Do not reflect arbitrary input values or user-controlled field names.
        return JSONResponse({'detail': 'Invalid request. Check the API schema.'}, status_code=422)

    def authorize(request: Request, key: Annotated[str | None, Security(key_header)]):
        if key is None or not key.isascii() or not compare_digest(key, request.app.state.api_key):
            raise HTTPException(401, 'Missing or invalid API key.')

    @contextmanager
    def serialized(request):
        lock = request.app.state.lock
        if not lock.acquire(blocking=False):
            raise HTTPException(503, 'Agent busy. Try again later.', headers={'Retry-After': '2'})
        try:
            yield request.app.state.service
        except NotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:
            # Do not expose upstream exception messages, prompts, or local paths.
            logger.error('Agent operation failed (%s)', type(exc).__name__)
            raise HTTPException(502, 'Agent operation failed. Inspect local service status.') from exc
        finally:
            lock.release()

    @app.get('/health')
    def health():
        return {'status': 'alive'}  # process liveness, not upstream readiness

    @app.get('/v1/metrics', dependencies=[Depends(authorize)])
    def metrics_snapshot():
        return metrics.snapshot()

    @app.post('/v1/query', response_model=QueryResponse, dependencies=[Depends(authorize)])
    def query(body: QueryRequest, request: Request):
        with serialized(request) as service:
            with timed("agent_query"):
                result = service.query(body.question, body.vacation_used)
            record_outcome(result.get("route"), result.get("status"))
            return result

    @app.get('/v1/tasks', response_model=TaskPage, dependencies=[Depends(authorize)])
    def tasks(request: Request, status: TaskStatus | None = None,
              limit: Annotated[int, Query(ge=1, le=20)] = 10,
              after_id: Annotated[int, Query(ge=0, le=9223372036854775807)] = 0):
        with serialized(request) as service:
            return service.tasks(status, limit, after_id)

    @app.get('/v1/approvals/{thread}', response_model=ApprovalResponse, dependencies=[Depends(authorize)])
    def approval(thread: str, request: Request):
        with serialized(request) as service:
            return service.approval(thread)

    @app.post('/v1/approvals/{thread}/decision', response_model=ApprovalResponse, dependencies=[Depends(authorize)])
    def decide(thread: str, body: ApprovalDecision, request: Request):
        with serialized(request) as service:
            with timed("approval_resume"):
                result = service.resume(thread, body.operation_id, body.approved)
            record_outcome(None, result.get("status"))
            return result

    return app


app = create_app()
