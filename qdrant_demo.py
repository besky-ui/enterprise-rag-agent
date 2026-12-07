
import argparse
import time

from embedding_demo import DOCUMENTS as BASE_DOCUMENTS
from embeddings.embedding_client import EmbeddingClient
from retrieval.qdrant_store import QdrantVectorStore


DOCUMENT_METADATA = {
    1: {"category": "security", "language": "en"},
    2: {"category": "hr", "language": "en"},
    3: {"category": "hr", "language": "en"},
    4: {"category": "it", "language": "en"},
    5: {"category": "ai", "language": "en"},
    6: {"category": "security", "language": "de"},
    7: {"category": "finance", "language": "en"}
}

DOCUMENTS = [
    {
        **document,
        **DOCUMENT_METADATA[document["id"]]
    }
    for document in BASE_DOCUMENTS
]


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Qdrant Semantic Search Demo"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--category",
        choices=[
            "security",
            "hr",
            "it",
            "ai",
            "finance"
        ],
        default=None
    )

    parser.add_argument(
        "--language",
        choices=["en", "de"],
        default=None
    )

    parser.add_argument(
        "--reindex",
        action="store_true"
    )

    parser.add_argument(
        "--exact",
        action="store_true"
    )

    parser.add_argument(
        "--hnsw-ef",
        type=int,
        default=128
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1")

    if args.hnsw_ef < 1:
        parser.error("--hnsw-ef must be at least 1")

    return args


def main():

    args = parse_arguments()

    embedding_client = EmbeddingClient()
    vector_store = QdrantVectorStore()

    filters = {}

    if args.category:
        filters["category"] = args.category

    if args.language:
        filters["language"] = args.language

    print("\n--- QDRANT SEMANTIC SEARCH ---")
    print(f"Embedding model: {embedding_client.model}")
    print(f"Collection: {vector_store.collection_name}")
    print(f"Top-k: {args.top_k}")
    print(f"Threshold: {args.threshold}")
    print(f"Filters: {filters or 'None'}")
    print(f"Exact search: {args.exact}")
    print(f"HNSW ef: {args.hnsw_ef}")

    try:

        created = vector_store.ensure_collection()

        print(
            "\nCollection created."
            if created
            else "\nExisting collection found."
        )

        vector_store.ensure_payload_indexes([
            "category",
            "language"
        ])

        if (
            args.reindex
            or vector_store.count() != len(DOCUMENTS)
        ):

            print("\nGenerating document embeddings...")

            start_time = time.perf_counter()

            vectors = embedding_client.embed_batch([
                document["text"]
                for document in DOCUMENTS
            ])

            embedding_time = (
                time.perf_counter() - start_time
            )

            upload_start = time.perf_counter()

            indexed = vector_store.upsert_documents(
                documents=DOCUMENTS,
                vectors=vectors
            )

            upload_time = (
                time.perf_counter() - upload_start
            )

            print("\n--- INDEXING METRICS ---")
            print(f"Indexed documents: {indexed}")
            print(f"Embedding duration: {embedding_time:.3f} s")
            print(f"Database upload: {upload_time:.3f} s")

        else:

            print(
                "\nReusing existing document embeddings."
            )

        info = vector_store.get_collection_info()

        print("\n--- COLLECTION INFORMATION ---")
        print(f"Status: {info.status}")
        print(f"Stored points: {vector_store.count()}")
        print(f"Vector dimensions: {vector_store.vector_size}")
        print(f"Indexed vectors: {info.indexed_vectors_count}")
        print(f"Payload indexes: {list(info.payload_schema)}")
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

                query_vector = (
                    embedding_client.embed_query(query)
                )

                embedding_time = (
                    time.perf_counter() - start_time
                )

                search_start = time.perf_counter()

                results = vector_store.search(
                    query_vector=query_vector,
                    top_k=args.top_k,
                    score_threshold=args.threshold,
                    filters=filters,
                    exact=args.exact,
                    hnsw_ef=args.hnsw_ef
                )

                search_time = (
                    time.perf_counter() - search_start
                )

                print("\n--- SEARCH RESULTS ---\n")

                if not results:

                    print(
                        "No sufficiently relevant "
                        "documents found.\n"
                    )

                for rank, result in enumerate(
                    results,
                    start=1
                ):

                    print(f"Rank {rank}: {result['title']}")
                    print(f"Score: {result['score']:.6f}")
                    print(f"Category: {result.get('category')}")
                    print(f"Language: {result.get('language')}")
                    print(f"Content: {result['text']}\n")

                print("--- PERFORMANCE METRICS ---")

                print(
                    f"Query embedding: "
                    f"{embedding_time:.4f} s"
                )

                print(
                    f"Database search: "
                    f"{search_time:.6f} s"
                )

                print(
                    f"Total duration: "
                    f"{embedding_time + search_time:.4f} s"
                )

                print(
                    f"Returned documents: {len(results)}\n"
                )

            except Exception as error:

                print(f"\nSearch failed: {error}\n")

    except Exception as error:

        print(f"\nError: {error}")
        print("Make sure Docker and Ollama are running.")

    finally:

        vector_store.close()


if __name__ == "__main__":
    main()
