
import math
import time

from embeddings.embedding_client import EmbeddingClient


DOCUMENTS = [
    {
        "id": 1,
        "title": "Data Security Policy",
        "text": (
            "Sensitive company information must be encrypted "
            "at rest and in transit. Access is restricted "
            "to authorized personnel."
        )
    },
    {
        "id": 2,
        "title": "Vacation Policy",
        "text": (
            "Employees receive 25 paid vacation days per year. "
            "Holiday requests must be approved by their manager."
        )
    },
    {
        "id": 3,
        "title": "Remote Work Policy",
        "text": (
            "Employees may work remotely up to three days "
            "per week with approval from their supervisor."
        )
    },
    {
        "id": 4,
        "title": "IT Support",
        "text": (
            "Technical issues should be reported to the "
            "IT helpdesk through the internal ticketing system."
        )
    },
    {
        "id": 5,
        "title": "AI Infrastructure",
        "text": (
            "The enterprise AI assistant uses local language "
            "models and retrieval-augmented generation "
            "to answer questions based on internal documents."
        )
    },
    {
        "id": 6,
        "title": "Datenschutzrichtlinie",
        "text": (
            "Personenbezogene Daten müssen vertraulich "
            "behandelt und vor unbefugtem Zugriff "
            "geschützt werden."
        )
    },
    {
        "id": 7,
        "title": "Travel Expenses",
        "text": (
            "Business travel expenses are reimbursed "
            "after submitting receipts to the finance department."
        )
    }
]


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Vectors must have identical dimensions."
        )

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    norm_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if norm_a == 0 or norm_b == 0:
        raise ValueError(
            "Cosine similarity is undefined for zero vectors."
        )

    similarity = dot_product / (norm_a * norm_b)

    return max(-1.0, min(1.0, similarity))


def semantic_search(
    query_vector: list[float],
    documents: list[dict],
    document_vectors: list[list[float]],
    top_k: int = 3
) -> list[dict]:

    results = []

    for document, vector in zip(
        documents,
        document_vectors,
        strict=True
    ):

        score = cosine_similarity(
            query_vector,
            vector
        )

        results.append({
            **document,
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


def main():

    client = EmbeddingClient()

    print("\n--- SEMANTIC SEARCH DEMO ---")
    print(f"Embedding model: {client.model}")
    print(f"Base URL: {client.base_url}")
    print(f"Documents: {len(DOCUMENTS)}")

    print("\nGenerating document embeddings...")

    start_time = time.perf_counter()

    try:
        document_vectors = client.embed_batch([
            document["text"]
            for document in DOCUMENTS
        ])

    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}")
        return

    indexing_time = time.perf_counter() - start_time

    first_vector = document_vectors[0]

    vector_norm = math.sqrt(
        sum(value * value for value in first_vector)
    )

    print("\n--- EMBEDDING INFORMATION ---")
    print(f"Dimensions: {len(first_vector)}")
    print(f"Vector norm: {vector_norm:.6f}")

    print(
        "First 10 values:",
        [round(value, 6) for value in first_vector[:10]]
    )

    print(f"Indexed documents: {len(document_vectors)}")
    print(f"Indexing duration: {indexing_time:.3f} s")

    print("\nType 'exit' to quit.\n")

    while True:

        try:
            query = input("Search query: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break

        if query.lower() == "exit":
            print("Session ended.")
            break

        if not query:
            continue

        try:
            start_time = time.perf_counter()

            query_vector = client.embed_query(query)

            embedding_time = time.perf_counter() - start_time

            search_start = time.perf_counter()

            results = semantic_search(
                query_vector=query_vector,
                documents=DOCUMENTS,
                document_vectors=document_vectors,
                top_k=3
            )

            search_time = time.perf_counter() - search_start

            print("\n--- SEARCH RESULTS ---\n")

            for rank, result in enumerate(results, start=1):

                print(f"Rank {rank}: {result['title']}")
                print(f"Score: {result['score']:.6f}")
                print(f"Content: {result['text']}\n")

            print("--- PERFORMANCE METRICS ---")
            print(f"Query embedding: {embedding_time:.4f} s")
            print(f"Vector search: {search_time:.6f} s")

            print(
                f"Total duration: "
                f"{embedding_time + search_time:.4f} s\n"
            )

        except (RuntimeError, ValueError) as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()
