
import argparse
import time
from statistics import mean

from embeddings.embedding_client import EmbeddingClient
from retrieval.qdrant_store import QdrantVectorStore
from retrieval.hybrid_search import HybridRetriever
from retrieval_evaluation import (
    TEST_CASES,
    evaluate_retrieval
)


MODES = ["dense", "bm25", "hybrid"]


ADDITIONAL_TEST_CASES = [
    {
        "query": "25",
        "relevant_ids": {2}
    },
    {
        "query": "internal ticketing system",
        "relevant_ids": {4}
    },
    {
        "query": "Where should I submit travel receipts?",
        "relevant_ids": {7}
    },
    {
        "query": "What is the exact annual salary of our IT manager?",
        "relevant_ids": set()
    }
]


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Hybrid Retrieval Demo"
    )

    parser.add_argument(
        "--collection",
        choices=[
            "enterprise_documents",
            "enterprise_files"
        ],
        default="enterprise_documents"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60
    )

    parser.add_argument(
        "--category",
        choices=[
            "security",
            "hr",
            "it",
            "ai",
            "finance",
            "general"
        ],
        default=None
    )

    parser.add_argument(
        "--language",
        choices=["en", "de", "unknown"],
        default=None
    )

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= args.candidate_k:

        parser.error(
            "--top-k must be between 1 and --candidate-k"
        )

    if not -1 <= args.threshold <= 1:
        parser.error("Invalid similarity threshold.")

    if args.rrf_k < 1:
        parser.error("--rrf-k must be positive.")

    if args.evaluate and (
        args.collection != "enterprise_documents"
        or args.category
        or args.language
    ):

        parser.error(
            "Evaluation requires the unfiltered "
            "enterprise_documents collection."
        )

    return args


def print_rankings(rankings: dict):

    for mode in MODES:

        print(f"\n--- {mode.upper()} SEARCH ---\n")

        results = rankings[mode]

        if not results:
            print("No results.")
            continue

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"Rank {rank}: {result['title']}")
            print(f"Document ID: {result['id']}")

            if mode == "dense":

                print(
                    f"Cosine similarity: "
                    f"{result['score']:.6f}"
                )

            elif mode == "bm25":

                print(
                    f"BM25 score: "
                    f"{result['score']:.6f}"
                )

            else:

                print(
                    f"RRF score: "
                    f"{result['rrf_score']:.6f}"
                )

                print(
                    f"Dense rank: "
                    f"{result['dense_rank']}"
                )

                print(
                    f"BM25 rank: "
                    f"{result['bm25_rank']}"
                )

            print(f"Content: {result['text']}\n")


def run_evaluation(
    retriever: HybridRetriever,
    top_k: int
):

    test_cases = (
        TEST_CASES + ADDITIONAL_TEST_CASES
    )

    metrics = {
        mode: []
        for mode in MODES
    }

    rejection_results = {
        mode: []
        for mode in MODES
    }

    durations = []

    print("\n--- HYBRID RETRIEVAL EVALUATION ---")
    print(f"Test cases: {len(test_cases)}")
    print(f"Top-k: {top_k}")

    for number, case in enumerate(
        test_cases,
        start=1
    ):

        query = case["query"]
        relevant_ids = case["relevant_ids"]

        start_time = time.perf_counter()

        rankings = retriever.search_all(
            query=query,
            top_k=top_k
        )

        durations.append(
            time.perf_counter() - start_time
        )

        print(f"\n--- TEST {number} ---")
        print(f"Query: {query}")
        print(f"Expected IDs: {sorted(relevant_ids)}")

        for mode in MODES:

            retrieved_ids = [
                result["id"]
                for result in rankings[mode]
            ]

            print(
                f"{mode.upper():>7}: "
                f"{retrieved_ids}"
            )

            if relevant_ids:

                result = evaluate_retrieval(
                    retrieved_ids=retrieved_ids,
                    relevant_ids=relevant_ids,
                    top_k=top_k
                )

                metrics[mode].append(result)

            else:

                rejection_results[mode].append(
                    float(not retrieved_ids)
                )

    print("\n--- AGGREGATED METRICS ---\n")

    for mode in MODES:

        print(f"\n{mode.upper()} RETRIEVAL")

        for key, label in [
            ("hit", f"Hit Rate@{top_k}"),
            ("top1", "Top-1 Accuracy"),
            ("precision_at_k", f"Precision@{top_k}"),
            ("returned_precision", "Returned Precision"),
            ("recall", f"Recall@{top_k}"),
            ("reciprocal_rank", "MRR")
        ]:

            value = mean(
                result[key]
                for result in metrics[mode]
            )

            print(f"{label}: {value:.4f}")

        rejection_rate = mean(
            rejection_results[mode]
        )

        print(
            f"Correct Rejection Rate: "
            f"{rejection_rate:.4f}"
        )

    print(
        f"\nMean combined retrieval latency: "
        f"{mean(durations) * 1000:.2f} ms"
    )

    print(
        "Latency includes query embedding, "
        "dense search, BM25 and RRF."
    )


def main():

    args = parse_arguments()

    embedding_client = EmbeddingClient()

    vector_store = QdrantVectorStore(
        collection_name=args.collection
    )

    filters = {}

    if args.category:
        filters["category"] = args.category

    if args.language:
        filters["language"] = args.language

    print("\n--- HYBRID SEARCH DEMO ---")
    print(f"Collection: {args.collection}")
    print(f"Embedding model: {embedding_client.model}")
    print(f"Top-k: {args.top_k}")
    print(f"Candidate-k: {args.candidate_k}")
    print(f"Dense threshold: {args.threshold}")
    print(f"RRF k: {args.rrf_k}")
    print(f"Filters: {filters or 'None'}")

    try:

        if not vector_store.client.collection_exists(
            collection_name=args.collection
        ):

            raise RuntimeError(
                "Collection does not exist. "
                "Index your documents first."
            )

        vector_store.ensure_collection()

        print("\nBuilding BM25 index...")

        start_time = time.perf_counter()

        retriever = HybridRetriever(
            embedding_client=embedding_client,
            vector_store=vector_store,
            filters=filters,
            dense_threshold=args.threshold,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k
        )

        duration = time.perf_counter() - start_time

        print(
            f"Indexed documents: "
            f"{len(retriever.documents)}"
        )

        print(
            f"BM25 initialization: "
            f"{duration:.3f} s"
        )

        if args.evaluate:

            run_evaluation(
                retriever=retriever,
                top_k=args.top_k
            )

            return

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

                rankings = retriever.search_all(
                    query=query,
                    top_k=args.top_k
                )

                duration = (
                    time.perf_counter() - start_time
                )

                print_rankings(rankings)

                print("--- PERFORMANCE ---")

                print(
                    f"Combined retrieval: "
                    f"{duration:.4f} s\n"
                )

            except Exception as error:

                print(f"\nSearch failed: {error}\n")

    finally:

        vector_store.close()


if __name__ == "__main__":
    main()