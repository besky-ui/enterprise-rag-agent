from agent_telemetry import measure, count_tool
import math
import operator
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class CalculateArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    operation: Literal['add', 'subtract', 'multiply', 'divide']
    a: float = Field(ge=-1e12, le=1e12, allow_inf_nan=False)
    b: float = Field(ge=-1e12, le=1e12, allow_inf_nan=False)


class KnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)


OPERATIONS = {
    'add': operator.add,
    'subtract': operator.sub,
    'multiply': operator.mul,
    'divide': operator.truediv,
}


def calculate(args: CalculateArgs) -> dict:
    if args.operation == 'divide' and args.b == 0:
        return {'ok': False, 'error': 'Division by zero is undefined.'}
    result = OPERATIONS[args.operation](args.a, args.b)
    if not math.isfinite(result):
        return {'ok': False, 'error': 'Non-finite result.'}
    return {'ok': True, 'result': result}


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name: str, description: str, schema: type[BaseModel], handler: Callable):
        if name in self._tools:
            raise ValueError(f'Duplicate tool: {name}')
        self._tools[name] = (description, schema, handler)

    def schemas(self) -> list[dict]:
        return [
            {'type': 'function', 'function': {
                'name': name, 'description': description,
                'parameters': schema.model_json_schema(),
            }}
            for name, (description, schema, _) in self._tools.items()
        ]

    @measure("tool")
    def execute(self, name: str, arguments: dict) -> dict:
        count_tool(name)
        if name not in self._tools:
            return {'ok': False, 'error': 'Unknown or unauthorized tool.'}
        _, schema, handler = self._tools[name]
        try:
            validated = schema.model_validate(arguments)
        except ValidationError:
            return {'ok': False, 'error': 'Invalid tool arguments. Check the schema.'}
        try:
            return handler(validated)
        except Exception:
            # Do not expose stack traces or local secrets to the model.
            return {'ok': False, 'error': 'Tool execution failed.'}


def build_registry(knowledge_handler: Callable | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register('calculate', 'Perform one arithmetic operation on two numbers. Use for arithmetic questions.', CalculateArgs, calculate)
    if knowledge_handler is not None:
        registry.register('search_company_knowledge', 'Answer a question about internal company policies using the existing RAG system. Ask a complete question, not keywords. Use before making claims about company policies.', KnowledgeArgs, knowledge_handler)
    return registry
