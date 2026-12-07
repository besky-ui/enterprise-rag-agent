
import argparse
import time

from embedding_demo import DOCUMENTS
from embeddings.embedding_client import EmbeddingClient
from retrieval.qdrant_store import QdrantVectorStore
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Qdrant Semantic Search Demo"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Maximum number of search results"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Minimum cosine similarity score"
    )

    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Regenerate and upsert document embeddings"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1")

    return args


def main():

    args = parse_arguments()

    embedding_client = EmbeddingClient()

    vector_store = QdrantVectorStore(
        collection_name="enterprise_documents",
        vector_size=1024
    )

    print("\n--- QDRANT SEMANTIC SEARCH ---")
    print(f"Embedding model: {embedding_client.model}")
    print(f"Qdrant URL: {vector_store.url}")
    print(f"Collection: {vector_store.collection_name}")
    print(f"Top-k: {args.top_k}")
    print(f"Similarity threshold: {args.threshold}")

    try:

        created = vector_store.ensure_collection()

        if created:
            print("\nCollection created.")

        else:
            print("\nExisting collection found.")

        existing_count = vector_store.count()

        if (
            args.reindex
            or existing_count != len(DOCUMENTS)
        ):

            print("\nGenerating document embeddings...")

            start_time = time.perf_counter()

            vectors = embedding_client.embed_batch([
                document["text"]
                for document in DOCUMENTS
            ])

            embedding_duration = (
                time.perf_counter() - start_time
            )

            print("Uploading vectors to Qdrant...")

            upload_start = time.perf_counter()

            indexed = vector_store.upsert_documents(
                documents=DOCUMENTS,
                vectors=vectors
            )

            upload_duration = (
                time.perf_counter() - upload_start
            )

            print("\n--- INDEXING METRICS ---")
            print(f"Indexed documents: {indexed}")

            print(
                f"Embedding duration: "
                f"{embedding_duration:.3f} s"
            )

            print(
                f"Database upload: "
                f"{upload_duration:.3f} s"
            )

        else:

            print(
                "\nReusing existing document embeddings."
            )

            print(
                "No document embedding generation required."
            )

        info = vector_store.get_collection_info()

        print("\n--- COLLECTION INFORMATION ---")
        print(f"Status: {info.status}")
        print(f"Stored points: {vector_store.count()}")
        print(f"Vector dimensions: {vector_store.vector_size}")
        print("Distance metric: COSINE")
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
                    score_threshold=args.threshold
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

                else:

                    for rank, result in enumerate(
                        results,
                        start=1
                    ):

                        print(
                            f"Rank {rank}: "
                            f"{result['title']}"
                        )

                        print(
                            f"Score: "
                            f"{result['score']:.6f}"
                        )

                        print(
                            f"Content: "
                            f"{result['text']}\n"
                        )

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

            except (
                RuntimeError,
                ValueError,
                ResponseHandlingException,
                UnexpectedResponse
            ) as error:

                print(f"\nSearch failed: {error}\n")

    except (
        RuntimeError,
        ValueError,
        ResponseHandlingException,
        UnexpectedResponse
    ) as error:

        print(f"\nError: {error}")
        print("Make sure Docker and Ollama are running.")

    finally:

        vector_store.close()


if __name__ == "__main__":
    main()
