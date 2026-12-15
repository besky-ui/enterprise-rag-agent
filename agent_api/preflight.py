"""Read-only checks from the API's own network namespace. No prompts or mutations."""
import sys
import requests
from agent_api.config import AgentConfig


def check(config, get=requests.get):
    errors = []
    try:
        response = get(config.ollama_url + '/api/tags', timeout=5, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError('non-200 response')
        names = {m.get('name') for m in response.json()['models']}
        for name in sorted({config.agent_model, config.rag_model, 'qwen3-embedding:0.6b'}):
            if name not in names and name + ':latest' not in names:
                errors.append(f'Ollama: missing installed model {name}')
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
        errors.append('Ollama unreachable or invalid response. Check host connection and service.')
    try:
        response = get(config.qdrant_url + '/collections/enterprise_documents', timeout=5, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError('non-200 response')
        info = response.json()['result']
        vectors = info['config']['params']['vectors']
        if vectors['size'] != 1024 or vectors['distance'].lower() != 'cosine':
            errors.append('Qdrant: incompatible vector configuration.')
        if not info['points_count']:
            errors.append('Qdrant: enterprise_documents is empty.')
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
        errors.append('Qdrant unreachable or collection unavailable.')
    return errors


def main():
    try:
        config = AgentConfig.from_env()
    except ValueError as exc:
        print(f'FAIL: {exc}')
        return 1
    print(f'Agent model: {config.agent_model}; RAG model: {config.rag_model}; context: {config.context}')
    errors = check(config)
    for error in errors:
        print('FAIL:', error)
    if not errors:
        print('PASS: Ollama models installed; Qdrant collection non-empty and compatible.')
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
