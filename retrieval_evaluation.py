
import argparse
import time
from statistics import mean

from embeddings.embedding_client import EmbeddingClient
from retrieval.qdrant_store import QdrantVectorStore


TEST_CASES = [
    {
        "query": "How many days of holiday do I get?",
        "relevant_ids": {2}
    },
    {
        "query": "Can I do my job from home?",
        "relevant_ids": {3}
    },
    {
        "query": "How do we protect confidential information?",
        "relevant_ids": {1, 6}
    },
    {
        "query": "Wie viele Ferientage stehen mir zu?",
        "relevant_ids": {2}
    },
    {
        "query": "How does our internal chatbot generate answers?",
        "relevant_ids": {5}
    },
    {
        "query": "How do I cook Japanese ramen?",
        "relevant_ids": set()
    }
]


def evaluate_retrieval(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    top_k: int
) -> dict:

    retrieved_ids = retrieved_ids[:top_k]
    relevant_retrieved = (
        set(retrieved_ids) & relevant_ids
    )

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if document_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return {
        "hit": float(bool(relevant_retrieved)),

        "top1": float(
            bool(retrieved_ids)
            and retrieved_ids[0] in relevant_ids
        ),

        "precision_at_k": (
            len(relevant_retrieved) / top_k
        ),

        "returned_precision": (
            len(relevant_retrieved) / len(retrieved_ids)
            if retrieved_ids else 0.0
        ),

        "recall": (
            len(relevant_retrieved) / len(relevant_ids)
            if relevant_ids else 0.0
        ),

        "reciprocal_rank": reciprocal_rank
    }


def evaluate_filters(
    embedding_client: EmbeddingClient,
    vector_store: QdrantVectorStore
):

    print("\n--- METADATA FILTER TESTS ---")

    query_vector = embedding_client.embed_query(
        "How do we protect confidential information?"
    )

    filter_tests = [
        ({"category": "security"}, {1, 6}),
        ({"language": "de"}, {6}),
        (
            {"category": "security", "language": "de"},
            {6}
        ),
        (
            {"category": "finance", "language": "de"},
            set()
        )
    ]

    passed = 0

    for filters, expected_ids in filter_tests:

        results = vector_store.search(
            query_vector=query_vector,
            top_k=7,
            filters=filters,
            score_threshold=None,
            exact=True
        )

        actual_ids = {
            result["id"]
            for result in results
        }

        success = actual_ids == expected_ids
        passed += int(success)

        status = "PASS" if success else "FAIL"

        print(f"\nFilters: {filters}")
        print(f"Expected: {sorted(expected_ids)}")
        print(f"Retrieved: {sorted(actual_ids)}")
        print(f"Result: {status}")

    print(
        f"\nFilter tests passed: "
        f"{passed}/{len(filter_tests)}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Automated Retrieval Evaluation"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")

    embedding_client = EmbeddingClient()
    vector_store = QdrantVectorStore()

    positive_results = []
    negative_results = []
    latencies = []

    print("\n--- RETRIEVAL EVALUATION ---")
    print(f"Top-k: {args.top_k}")
    print(f"Threshold: {args.threshold}")
    print(f"Test cases: {len(TEST_CASES)}")

    try:

        vector_store.ensure_collection()

        if vector_store.count() == 0:
            raise RuntimeError(
                "Collection is empty. "
                "Run qdrant_demo.py --reindex first."
            )

        for index, case in enumerate(
            TEST_CASES,
            start=1
        ):

            query = case["query"]
            relevant_ids = case["relevant_ids"]

            start_time = time.perf_counter()

            query_vector = embedding_client.embed_query(
                query
            )

            results = vector_store.search(
                query_vector=query_vector,
                top_k=args.top_k,
                score_threshold=args.threshold
            )

            duration = time.perf_counter() - start_time
            latencies.append(duration)

            retrieved_ids = [
                result["id"]
                for result in results
            ]

            print(f"\n--- TEST {index} ---")
            print(f"Query: {query}")
            print(f"Expected IDs: {sorted(relevant_ids)}")
            print(f"Retrieved IDs: {retrieved_ids}")

            if relevant_ids:

                metrics = evaluate_retrieval(
                    retrieved_ids,
                    relevant_ids,
                    args.top_k
                )

                positive_results.append(metrics)

                print(f"Hit: {metrics['hit']:.0f}")
                print(f"Top-1: {metrics['top1']:.0f}")

                print(
                    f"Precision@{args.top_k}: "
                    f"{metrics['precision_at_k']:.3f}"
                )

                print(
                    f"Returned precision: "
                    f"{metrics['returned_precision']:.3f}"
                )

                print(
                    f"Recall@{args.top_k}: "
                    f"{metrics['recall']:.3f}"
                )

                print(
                    f"Reciprocal rank: "
                    f"{metrics['reciprocal_rank']:.3f}"
                )

            else:

                rejected = not retrieved_ids
                negative_results.append(float(rejected))

                print(
                    f"Correctly rejected: {rejected}"
                )

            print(f"Latency: {duration:.4f} s")

        print("\n--- AGGREGATED METRICS ---")

        for key, label in [
            ("hit", f"Hit Rate@{args.top_k}"),
            ("top1", "Top-1 Accuracy"),
            (
                "precision_at_k",
                f"Mean Precision@{args.top_k}"
            ),
            ("returned_precision", "Mean Returned Precision"),
            ("recall", f"Mean Recall@{args.top_k}"),
            ("reciprocal_rank", "MRR")
        ]:

            value = mean(
                result[key]
                for result in positive_results
            )

            print(f"{label}: {value:.4f}")

        print(
            f"Correct Rejection Rate: "
            f"{mean(negative_results):.4f}"
        )

        print(
            f"Mean query latency: "
            f"{mean(latencies) * 1000:.2f} ms"
        )

        evaluate_filters(
            embedding_client,
            vector_store
        )

    finally:

        vector_store.close()


if __name__ == "__main__":
    main()
