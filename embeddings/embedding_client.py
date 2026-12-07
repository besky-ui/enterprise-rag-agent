
import requests


class EmbeddingClient:

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434",
        keep_alive: str = "10m",
        timeout: int = 180
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.timeout = timeout

    def embed_batch(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Embedding input must not be empty."
            )

        payload = {
            "model": self.model,
            "input": texts,
            "keep_alive": self.keep_alive,
            "truncate": False
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/embed",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()
            result = response.json()

            if "error" in result:
                raise RuntimeError(result["error"])

            embeddings = result.get("embeddings", [])

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Unexpected number of embeddings."
                )

            if not embeddings[0]:
                raise RuntimeError(
                    "Received an empty embedding."
                )

            dimension = len(embeddings[0])

            if any(len(vector) != dimension for vector in embeddings):
                raise RuntimeError(
                    "Inconsistent embedding dimensions."
                )

            return embeddings

        except requests.exceptions.Timeout as error:
            raise RuntimeError(
                "The embedding request timed out."
            ) from error

        except requests.exceptions.ConnectionError as error:
            raise RuntimeError(
                "Could not connect to the Ollama server."
            ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Embedding request failed: {error}"
            ) from error

    def embed(self, text: str) -> list[float]:

        return self.embed_batch([text])[0]

    def embed_query(self, query: str) -> list[float]:

        instruction = (
            "Given a user question, retrieve relevant "
            "documents that answer the question."
        )

        formatted_query = (
            f"Instruct: {instruction}\n"
            f"Query:{query}"
        )

        return self.embed(formatted_query)
