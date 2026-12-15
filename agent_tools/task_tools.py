"""Validated task tools with application-enforced confirmation of every write."""
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_tools.registry import ToolRegistry
from agent_tools.task_store import TaskStore

Status = Literal['pending', 'in_progress', 'done']
Priority = Literal['low', 'normal', 'high']


class TaskArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)


class CreateTaskArgs(TaskArgs):
    title: str = Field(min_length=1, max_length=160)
    priority: Priority = 'normal'


class GetTaskArgs(TaskArgs):
    task_id: int | None = Field(default=None, ge=1)
    title: str | None = Field(default=None, min_length=1, max_length=160)

    @model_validator(mode='after')
    def exactly_one_selector(self):
        if (self.task_id is None) == (self.title is None):
            raise ValueError('Provide exactly one of task_id or title.')
        return self


class ListTasksArgs(TaskArgs):
    status: Status | None = None
    limit: int = Field(default=10, ge=1, le=20)
    after_id: int = Field(default=0, ge=0)


class UpdateTaskArgs(GetTaskArgs):
    status: Status | None = None
    priority: Priority | None = None

    @model_validator(mode='after')
    def has_changes(self):
        if self.status is None and self.priority is None:
            raise ValueError('Specify status or priority.')
        return self


class ApprovalGate:
    """Reject by default; a denial blocks further writes in the same request."""
    def __init__(self, confirm: Callable[[dict], bool] | None = None):
        self.confirm = confirm
        self.blocked = False

    def begin_request(self):
        self.blocked = False

    def approve(self, proposal: dict) -> bool:
        if self.blocked:
            return False
        try:
            approved = self.confirm is not None and self.confirm(proposal) is True
        except (Exception, KeyboardInterrupt):
            approved = False
        if not approved:
            self.blocked = True
        return approved


def register_task_tools(registry: ToolRegistry, store: TaskStore,
                        gate: ApprovalGate | None = None) -> ApprovalGate:
    gate = gate if gate is not None else ApprovalGate()

    def denied():
        return {'ok': False, 'error': 'User approval denied or unavailable. No change made.'}

    def missing():
        return {'ok': False, 'error': 'Task not found.'}

    def stale():
        return {'ok': False, 'error': 'Task changed or disappeared after approval. No change made.'}

    def create(args: CreateTaskArgs):
        change = args.model_dump()
        if not gate.approve({'operation': 'create_task', 'new_task': change.copy()}):
            return denied()
        return {'ok': True, 'task': store.create(**change)}

    def resolve(args: GetTaskArgs):
        if args.task_id is not None:
            task = store.get(args.task_id)
            return task, None if task is not None else missing()
        matches = store.find_by_title(args.title)
        if not matches:
            return None, {'ok': False, 'error': 'No exact title match. List tasks or ask for the exact title.'}
        if len(matches) > 1:
            return None, {'ok': False, 'error': 'Ambiguous title. Ask the user which task ID they mean.',
                          'matches': [{'id': t['id'], 'title': t['title'], 'status': t['status'],
                                       'priority': t['priority']} for t in matches],
                          'matches_are_preview': True}
        return matches[0], None

    def get(args: GetTaskArgs):
        task, error = resolve(args)
        return error if error is not None else {'ok': True, 'task': task}

    def list_tasks(args: ListTasksArgs):
        return {'ok': True, **store.list(**args.model_dump())}

    def update(args: UpdateTaskArgs):
        task, error = resolve(args)
        if error is not None:
            return error
        change = args.model_dump(exclude={'task_id', 'title'}, exclude_none=True)
        if not gate.approve({'operation': 'update_task', 'current_task': task.copy(),
                             'changes': change.copy()}):
            return denied()
        result = store.update(task['id'], task['version'], **change)
        return {'ok': True, 'task': result} if result is not None else stale()

    def delete(args: GetTaskArgs):
        task, error = resolve(args)
        if error is not None:
            return error
        if not gate.approve({'operation': 'delete_task', 'current_task': task.copy()}):
            return denied()
        if not store.delete(task['id'], task['version']):
            return stale()
        return {'ok': True, 'deleted_task_id': task['id']}

    registry.register('create_task', 'Create one local task with title and priority only when requested. Requires explicit human confirmation outside the model.', CreateTaskArgs, create)
    registry.register('list_tasks', 'Read tasks from local storage. Optional status filter and pagination. Use next_after_id if has_more is true.', ListTasksArgs, list_tasks)
    registry.register('get_task', 'Read one existing task. Provide exactly one of title (exact task title) or task_id (known numeric ID). Prefer title when the user names a task.', GetTaskArgs, get)
    registry.register('update_task', 'Change status or priority of one existing task. Provide exactly one of title (exact task title) or task_id (known numeric ID). Prefer title when the user names a task. Requires human confirmation. Never guess an ID.', UpdateTaskArgs, update)
    registry.register('delete_task', 'Permanently delete one existing task only when requested. Provide exactly one of title (exact task title) or task_id (known numeric ID). Prefer title when the user names a task. Requires human confirmation. Never guess an ID.', GetTaskArgs, delete)
    return gate
