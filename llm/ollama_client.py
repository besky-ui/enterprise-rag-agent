
import json
from collections.abc import Iterator
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError


T = TypeVar("T", bound=BaseModel)


class OllamaClient:

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.3,
        context_window: int = 2048,
        keep_alive: str = "10m",
        timeout: int = 180
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.context_window = context_window
        self.keep_alive = keep_alive
        self.timeout = timeout

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool = False
    ) -> dict:

        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.context_window
            }
        }

    def _post(self, payload: dict) -> dict:

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()
            result = response.json()

            if "error" in result:
                raise RuntimeError(result["error"])

            return result

        except requests.exceptions.Timeout as error:
            raise RuntimeError(
                "The Ollama request timed out."
            ) from error

        except requests.exceptions.ConnectionError as error:
            raise RuntimeError(
                "Could not connect to the Ollama server."
            ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Ollama API request failed: {error}"
            ) from error

    def chat(self, messages: list[dict[str, str]]) -> dict:

        payload = self._build_payload(messages)

        return self._post(payload)

    def chat_stream(
        self,
        messages: list[dict[str, str]]
    ) -> Iterator[dict]:

        payload = self._build_payload(
            messages,
            stream=True
        )

        try:
            with requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self.timeout
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():

                    if not line:
                        continue

                    chunk = json.loads(line)

                    if "error" in chunk:
                        raise RuntimeError(chunk["error"])

                    yield chunk

                    if chunk.get("done"):
                        return

                raise RuntimeError(
                    "Stream ended before completion."
                )

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Ollama streaming failed: {error}"
            ) from error

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Invalid JSON received from Ollama."
            ) from error

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema: type[T]
    ) -> T:

        payload = self._build_payload(messages)

        payload["format"] = schema.model_json_schema()
        payload["options"]["temperature"] = 0.0

        result = self._post(payload)

        if not result.get("done"):
            raise RuntimeError(
                "Structured response did not complete."
            )

        if result.get("done_reason") == "length":
            raise RuntimeError(
                "Structured response was truncated."
            )

        content = result.get("message", {}).get("content")

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "No structured content received from Ollama."
            )

        try:
            return schema.model_validate_json(content)

        except ValidationError as error:
            raise RuntimeError(
                f"Structured output validation failed: {error}"
            ) from error
