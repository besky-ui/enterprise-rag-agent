
import random
import time
import uuid
from statistics import mean, median

from qdrant_client import QdrantClient, models


VECTOR_COUNT = 10_000
DIMENSIONS = 128
QUERY_COUNT = 30
TOP_K = 10
BATCH_SIZE = 250
SEED = 42


def random_vector(
    rng: random.Random
) -> list[float]:

    return [
        rng.uniform(-1.0, 1.0)
        for _ in range(DIMENSIONS)
    ]


def run_query(
    client: QdrantClient,
    collection: str,
    vector: list[float],
    exact: bool,
    hnsw_ef: int = 128
):

    start_time = time.perf_counter()

    response = client.query_points(
        collection_name=collection,
        query=vector,
        limit=TOP_K,
        search_params=models.SearchParams(
            exact=exact,
            hnsw_ef=hnsw_ef
        ),
        with_payload=False,
        with_vectors=False
    )

    duration = time.perf_counter() - start_time

    ids = {
        point.id
        for point in response.points
    }

    return ids, duration


def main():

    client = QdrantClient(
        url="http://127.0.0.1:6333",
        timeout=60
    )

    collection = (
        f"hnsw_benchmark_{uuid.uuid4().hex[:8]}"
    )

    rng = random.Random(SEED)
    created = False

    print("\n--- HNSW BENCHMARK ---")
    print(f"Collection: {collection}")
    print(f"Vectors: {VECTOR_COUNT}")
    print(f"Dimensions: {DIMENSIONS}")
    print(f"Queries: {QUERY_COUNT}")
    print(f"Top-k: {TOP_K}")

    try:

        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=DIMENSIONS,
                distance=models.Distance.COSINE
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100,
                full_scan_threshold=10
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=100,
                default_segment_number=1
            )
        )

        created = True

        print("\nCollection created successfully.")
        print("Generating and uploading vectors...")

        start_time = time.perf_counter()

        for offset in range(
            0,
            VECTOR_COUNT,
            BATCH_SIZE
        ):

            end = min(
                offset + BATCH_SIZE,
                VECTOR_COUNT
            )

            batch = [
                models.PointStruct(
                    id=index,
                    vector=random_vector(rng)
                )
                for index in range(offset, end)
            ]

            client.upsert(
                collection_name=collection,
                points=batch,
                wait=True
            )

            if end % 1000 == 0 or end == VECTOR_COUNT:
                print(
                    f"Uploaded: {end}/{VECTOR_COUNT}"
                )

        upload_duration = (
            time.perf_counter() - start_time
        )

        print(
            f"\nGeneration and upload: "
            f"{upload_duration:.2f} s"
        )

        print("\nWaiting for HNSW indexing...")

        index_start = time.perf_counter()
        deadline = time.monotonic() + 180

        while True:

            info = client.get_collection(
                collection_name=collection
            )

            indexed = info.indexed_vectors_count or 0

            print(
                f"Status: {info.status} | "
                f"Indexed vectors: "
                f"{indexed}/{VECTOR_COUNT}"
            )

            if (
                indexed >= VECTOR_COUNT
                and info.status == models.CollectionStatus.GREEN
            ):
                break

            if time.monotonic() >= deadline:

                raise RuntimeError(
                    "HNSW indexing could not be fully "
                    "confirmed within the timeout."
                )

            time.sleep(2)

        indexing_duration = (
            time.perf_counter() - index_start
        )

        stored_points = client.count(
            collection_name=collection,
            exact=True
        ).count

        print("\n--- INDEX INFORMATION ---")
        print(f"Stored points: {stored_points}")
        print(f"Indexed vectors: {indexed}")
        print(f"Index waiting time: {indexing_duration:.2f} s")
        print("HNSW m: 16")
        print("HNSW ef_construct: 100")
        print("Full scan threshold: 10")
        print("Indexing threshold: 100")

        queries = [
            random_vector(rng)
            for _ in range(QUERY_COUNT)
        ]

        exact_times = []
        exact_results = []

        print("\nRunning exact search baseline...")

        # Warm-up request
        run_query(
            client,
            collection,
            queries[0],
            exact=True
        )

        for query in queries:

            ids, duration = run_query(
                client,
                collection,
                query,
                exact=True
            )

            if len(ids) != TOP_K:
                raise RuntimeError(
                    "Unexpected number of exact search results."
                )

            exact_results.append(ids)
            exact_times.append(duration)

        exact_median = median(exact_times)

        print("\n--- EXACT SEARCH BASELINE ---")

        print(
            f"Mean latency: "
            f"{mean(exact_times) * 1000:.3f} ms"
        )

        print(
            f"Median latency: "
            f"{exact_median * 1000:.3f} ms"
        )

        print("\n--- ANN RESULTS ---")

        benchmark_results = []

        for ef in [16, 32, 64, 128, 256]:

            times = []
            recalls = []

            # Warm-up request
            run_query(
                client,
                collection,
                queries[0],
                exact=False,
                hnsw_ef=ef
            )

            for query, expected_ids in zip(
                queries,
                exact_results,
                strict=True
            ):

                actual_ids, duration = run_query(
                    client,
                    collection,
                    query,
                    exact=False,
                    hnsw_ef=ef
                )

                times.append(duration)

                recall = (
                    len(actual_ids & expected_ids)
                    / len(expected_ids)
                )

                recalls.append(recall)

            latency = median(times)
            average_recall = mean(recalls)

            speedup = (
                exact_median / latency
                if latency > 0 else 0.0
            )

            benchmark_results.append({
                "ef": ef,
                "recall": average_recall,
                "latency": latency,
                "speedup": speedup
            })

            print(f"\nHNSW ef: {ef}")

            print(
                f"Recall@{TOP_K}: "
                f"{average_recall:.4f}"
            )

            print(
                f"Mean latency: "
                f"{mean(times) * 1000:.3f} ms"
            )

            print(
                f"Median latency: "
                f"{latency * 1000:.3f} ms"
            )

            print(
                f"Speedup vs exact: "
                f"{speedup:.2f}x"
            )

        print("\n--- BENCHMARK SUMMARY ---")

        print(
            f"{'ef':>6} | "
            f"{'Recall@10':>10} | "
            f"{'Median ms':>10} | "
            f"{'Speedup':>8}"
        )

        print("-" * 46)

        for result in benchmark_results:

            print(
                f"{result['ef']:>6} | "
                f"{result['recall']:>10.4f} | "
                f"{result['latency'] * 1000:>10.3f} | "
                f"{result['speedup']:>7.2f}x"
            )

        print(
            f"\nExact search median: "
            f"{exact_median * 1000:.3f} ms"
        )

        print("\nBenchmark completed successfully.")

    except KeyboardInterrupt:

        print("\nBenchmark interrupted.")

    except Exception as error:

        print(f"\nBenchmark failed: {error}")
        raise

    finally:

        try:

            if created:

                print(
                    "\nRemoving temporary "
                    "benchmark collection..."
                )

                client.delete_collection(
                    collection_name=collection
                )

                print("Temporary collection removed.")

        finally:

            client.close()


if __name__ == "__main__":
    main()
