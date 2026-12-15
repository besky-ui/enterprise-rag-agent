from llm.ollama_client import OllamaClient
from agent_telemetry import measure


class ToolCallingClient(OllamaClient):
    """Use Ollama's native tools API without structured-output mode."""

    @measure("ollama_http")
    def _post(self, payload):
        return super()._post(payload)

    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> dict:
        payload = self._build_payload(messages, stream=False)
        payload['tools'] = tools
        payload['options']['num_predict'] = 512
        result = self._post(payload)
        if not result.get('done') or result.get('done_reason') == 'length':
            raise RuntimeError('Incomplete or truncated tool response.')
        message = result.get('message')
        if not isinstance(message, dict) or message.get('role') != 'assistant':
            raise RuntimeError('Invalid assistant message from Ollama.')
        return message
