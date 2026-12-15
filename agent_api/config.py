"""Process-owned model and infrastructure settings; never supplied by user prompts."""
from dataclasses import dataclass
from collections.abc import Mapping
from urllib.parse import urlsplit
import os
import re


def model_name(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}', value):
        raise ValueError('Invalid model name.')
    return value


def service_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        port = parts.port
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment or parts.path not in ('', '/')
                or any(c.isspace() for c in value) or '\\' in value
                or port == 0):
            raise ValueError()
    except ValueError:
        raise ValueError('Expected an HTTP(S) service origin, without credentials or path.') from None
    return value.rstrip('/')


@dataclass(frozen=True)
class AgentConfig:
    agent_model: str = 'qwen2.5:7b'
    rag_model: str = 'qwen2.5:7b'
    context: int = 4096
    ollama_url: str = 'http://127.0.0.1:11434'
    qdrant_url: str = 'http://127.0.0.1:6333'

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        agent = model_name(env.get('ENTERPRISE_MODEL', 'qwen2.5:7b'))
        rag = model_name(env.get('ENTERPRISE_RAG_MODEL', agent))
        try:
            context = int(env.get('ENTERPRISE_CONTEXT', '4096'))
        except ValueError:
            raise ValueError('ENTERPRISE_CONTEXT must be an integer.') from None
        if not 2048 <= context <= 32768:
            raise ValueError('ENTERPRISE_CONTEXT must be between 2048 and 32768.')
        return cls(agent, rag, context,
                   service_url(env.get('ENTERPRISE_OLLAMA_URL', 'http://127.0.0.1:11434')),
                   service_url(env.get('ENTERPRISE_QDRANT_URL', 'http://127.0.0.1:6333')))
