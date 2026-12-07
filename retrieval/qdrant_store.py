
from qdrant_client import QdrantClient, models


class QdrantVectorStore:

    def __init__(
        self,
        collection_name: str = "enterprise_documents",
        url: str = "http://127.0.0.1:6333",
        vector_size: int = 1024
    ):
        self.collection_name = collection_name
        self.url = url
        self.vector_size = vector_size

        self.client = QdrantClient(
            url=self.url,
            timeout=30
        )

    def ensure_collection(self) -> bool:

        if self.client.collection_exists(
            collection_name=self.collection_name
        ):
            info = self.get_collection_info()
            config = info.config.params.vectors

            if (
                not isinstance(config, models.VectorParams)
                or config.size != self.vector_size
                or config.distance != models.Distance.COSINE
            ):
                raise RuntimeError(
                    "Existing collection has an incompatible "
                    "vector configuration."
                )

            return False

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE
            )
        )

        return True

    def ensure_payload_indexes(
        self,
        fields: list[str]
    ) -> None:

        info = self.get_collection_info()
        existing_indexes = info.payload_schema or {}

        for field in fields:

            if field in existing_indexes:
                continue

            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True
            )

    def upsert_documents(
        self,
        documents: list[dict],
        vectors: list[list[float]]
    ) -> int:

        points = []

        for document, vector in zip(
            documents,
            vectors,
            strict=True
        ):

            if len(vector) != self.vector_size:
                raise ValueError(
                    "Unexpected embedding dimension."
                )

            payload = {
                key: value
                for key, value in document.items()
                if key != "id"
            }

            points.append(
                models.PointStruct(
                    id=document["id"],
                    vector=vector,
                    payload=payload
                )
            )

        if not points:
            return 0

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )

        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 3,
        score_threshold: float | None = None,
        filters: dict[str, str] | None = None,
        exact: bool = False,
        hnsw_ef: int = 128
    ) -> list[dict]:

        if len(query_vector) != self.vector_size:
            raise ValueError(
                "Unexpected query vector dimension."
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        if hnsw_ef < 1:
            raise ValueError(
                "hnsw_ef must be at least 1."
            )

        query_filter = None

        if filters:

            conditions = [
                models.FieldCondition(
                    key=key,
                    match=models.MatchValue(value=value)
                )
                for key, value in filters.items()
            ]

            query_filter = models.Filter(
                must=conditions
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            search_params=models.SearchParams(
                exact=exact,
                hnsw_ef=hnsw_ef
            ),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                **(point.payload or {}),
                "id": point.id,
                "score": point.score
            }
            for point in response.points
        ]

    def count(self) -> int:

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True
        )

        return result.count

    def get_collection_info(self):

        return self.client.get_collection(
            collection_name=self.collection_name
        )

    def close(self):

        self.client.close()
