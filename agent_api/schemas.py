"""Strict API request contracts and typed response envelopes."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class RequestModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)


class QueryRequest(RequestModel):
    question: str = Field(min_length=1, max_length=1000)
    vacation_used: int | None = Field(default=None, ge=0, le=366)


class ApprovalDecision(RequestModel):
    operation_id: str = Field(pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
    approved: bool


class Source(BaseModel):
    id: int | str
    title: str


class QueryResponse(BaseModel):
    route: str
    status: str
    answer: str | None
    node_path: list[str]
    specialist_path: list[str]
    approval_thread: str | None
    sources: list[Source]
    tool_calls: list[str]
    latency_ms: float


TaskStatus = Literal['pending', 'in_progress', 'done']


class Task(BaseModel):
    id: int
    title: str
    status: TaskStatus
    priority: Literal['low', 'normal', 'high']
    version: int
    created_at: str
    updated_at: str


class TaskPage(BaseModel):
    tasks: list[Task]
    has_more: bool
    next_after_id: int | None


class ApprovalResponse(BaseModel):
    thread: str
    operation_id: str
    proposal: dict | None
    status: str
    result: dict | None
    pending: bool
