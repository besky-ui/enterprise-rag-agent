import math
import re
from collections import Counter, defaultdict

from qdrant_client import models

from embeddings.embedding_client import EmbeddingClient
from retrieval.qdrant_store import QdrantVectorStore


STOP_WORDS = set("""
a an the is are was were be been being
do does did can could should would will
i me my we our you your they their
he she it its them us
how what when where which who why
of to in on at for from with by
and or as this that these those
get have has had
der die das den dem des ein eine einer
einem einen eines und oder ist sind
war waren wie was wann wo warum
ich mir mich wir uns ihr sie ihnen
mein meine mit von zu im in am
auf für darf dürfen kann können
muss müssen
""".split())


def tokenize(text: str) -> list[str]:

    tokens = re.findall(
        r"[^\W_]+(?:[-_][^\W_]+)*",
        text.casefold()
    )

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


class BM25Index:

    def __init__(
        self,
        documents: list[dict],
        k1: float = 1.5,
        b: float = 0.75
    ):

        if k1 <= 0:
            raise ValueError("k1 must be positive.")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            tokenize(
                f"{document['title']} {document['text']}"
            )
            for document in documents
        ]

        self.document_count = len(documents)

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_documents
        ]

        self.average_length = (
            sum(self.document_lengths)
            / self.document_count
            if self.document_count else 0.0
        )

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokenized_documents
        ]

        self.document_frequencies = Counter()

        for tokens in self.tokenized_documents:

            self.document_frequencies.update(
                set(tokens)
            )

    def calculate_idf(self, term: str) -> float:

        document_frequency = (
            self.document_frequencies.get(term, 0)
        )

        return math.log(
            1
            + (
                self.document_count
                - document_frequency
                + 0.5
            )
            / (document_frequency + 0.5)
        )

    def score(
        self,
        query_terms: list[str],
        document_index: int
    ) -> float:

        if self.average_length == 0:
            return 0.0

        frequencies = (
            self.term_frequencies[document_index]
        )

        document_length = (
            self.document_lengths[document_index]
        )

        length_normalization = (
            1 - self.b
            + self.b
            * document_length
            / self.average_length
        )

        score = 0.0

        for term in sorted(set(query_terms)):

            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            idf = self.calculate_idf(term)

            numerator = (
                frequency * (self.k1 + 1)
            )

            denominator = (
                frequency
                + self.k1 * length_normalization
            )

            score += (
                idf * numerator / denominator
            )

        return score

    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> list[dict]:

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        query_terms = tokenize(query)

        if not query_terms:
            return []

        results = []

        for index, document in enumerate(
            self.documents
        ):

            score = self.score(
                query_terms,
                index
            )

            if score <= 0:
                continue

            results.append({
                **document,
                "score": score,
                "bm25_score": score
            })

        results.sort(
            key=lambda item: (
                -item["score"],
                item["id"]
            )
        )

        return results[:top_k]


def reciprocal_rank_fusion(
    dense_results: list[dict],
    lexical_results: list[dict],
    top_k: int = 3,
    rrf_k: int = 60
) -> list[dict]:

    if rrf_k < 1:
        raise ValueError("rrf_k must be positive.")

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    scores = defaultdict(float)
    documents = {}

    for ranking_name, ranking in [
        ("dense", dense_results),
        ("bm25", lexical_results)
    ]:

        seen = set()

        for rank, document in enumerate(
            ranking,
            start=1
        ):

            document_id = document["id"]

            if document_id in seen:
                continue

            seen.add(document_id)

            scores[document_id] += (
                1 / (rrf_k + rank)
            )

            if document_id not in documents:

                documents[document_id] = {
                    **document,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None
                }

            documents[document_id][
                f"{ranking_name}_rank"
            ] = rank

            documents[document_id][
                f"{ranking_name}_score"
            ] = document["score"]

    results = []

    for document_id, score in scores.items():

        results.append({
            **documents[document_id],
            "score": score,
            "rrf_score": score
        })

    results.sort(
        key=lambda item: (
            -item["rrf_score"],
            item["id"]
        )
    )

    return results[:top_k]


def load_documents_from_qdrant(
    vector_store: QdrantVectorStore,
    filters: dict[str, str] | None = None
) -> list[dict]:

    documents = []
    offset = None
    scroll_filter = None

    if filters:

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key=key,
                    match=models.MatchValue(
                        value=value
                    )
                )
                for key, value in filters.items()
            ]
        )

    while True:

        points, offset = (
            vector_store.client.scroll(
                collection_name=(
                    vector_store.collection_name
                ),
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
        )

        for point in points:

            payload = point.payload or {}

            if not isinstance(point.id, int):
                raise RuntimeError(
                    "Expected integer document IDs."
                )

            if "title" not in payload or "text" not in payload:
                raise RuntimeError(
                    f"Invalid document payload: {point.id}"
                )

            documents.append({
                **payload,
                "id": point.id
            })

        if offset is None:
            break

    return documents


class HybridRetriever:

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vector_store: QdrantVectorStore,
        filters: dict[str, str] | None = None,
        dense_threshold: float = 0.4,
        candidate_k: int = 10,
        rrf_k: int = 60
    ):

        if candidate_k < 1:
            raise ValueError(
                "candidate_k must be positive."
            )

        if rrf_k < 1:
            raise ValueError(
                "rrf_k must be positive."
            )

        if not -1 <= dense_threshold <= 1:
            raise ValueError(
                "Invalid dense threshold."
            )

        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.filters = dict(filters or {})
        self.dense_threshold = dense_threshold
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        self.documents = load_documents_from_qdrant(
            vector_store=vector_store,
            filters=self.filters
        )

        self.bm25_index = BM25Index(
            documents=self.documents
        )

    def search_all(
        self,
        query: str,
        top_k: int = 3,
        query_vector: list[float] | None = None
    ) -> dict[str, list[dict]]:

        query = query.strip()

        if not query:
            raise ValueError(
                "Query must not be empty."
            )

        if not 1 <= top_k <= self.candidate_k:
            raise ValueError(
                "top_k must be between 1 and candidate_k."
            )

        if not self.documents:

            return {
                "dense": [],
                "bm25": [],
                "hybrid": []
            }

        # Reuse an embedding supplied by the RAG pipeline.
        if query_vector is None:
            query_vector = self.embedding_client.embed_query(query)

        dense_results = self.vector_store.search(
            query_vector=query_vector,
            top_k=self.candidate_k,
            score_threshold=self.dense_threshold,
            filters=self.filters,
            exact=True
        )

        lexical_results = self.bm25_index.search(
            query=query,
            top_k=self.candidate_k
        )

        hybrid_results = reciprocal_rank_fusion(
            dense_results=dense_results,
            lexical_results=lexical_results,
            top_k=top_k,
            rrf_k=self.rrf_k
        )

        return {
            "dense": dense_results[:top_k],
            "bm25": lexical_results[:top_k],
            "hybrid": hybrid_results
        }
