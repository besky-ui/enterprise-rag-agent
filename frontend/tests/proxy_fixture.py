"""Disposable CI-only API. Real FastAPI middleware/contract, no Ollama or data."""
from contextlib import contextmanager
import uvicorn
from agent_api.main import create_app


class Fixture:
    def query(self, question, vacation_used):
        return {'route': 'general', 'status': 'completed', 'answer': question,
                'node_path': ['supervisor', 'general', 'finalize'], 'specialist_path': [],
                'approval_thread': None, 'sources': [], 'tool_calls': [], 'latency_ms': 0.1}

    def tasks(self, status, limit, after_id):
        assert (status, limit, after_id) == ('pending', 2, 42)
        return {'tasks': [], 'has_more': False, 'next_after_id': None}


@contextmanager
def factory():
    yield Fixture()


if __name__ == '__main__':
    uvicorn.run(create_app(factory, api_key='ci-proxy-test-key-not-a-real-secret'),
                host='0.0.0.0', port=8000, access_log=False)
