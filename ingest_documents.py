
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from qdrant_client import models

from embeddings.embedding_client import EmbeddingClient
from ingestion.chunker import DocumentChunker
from ingestion.document_loader import (
    calculate_hash,
    discover_documents,
    load_document
)
from retrieval.qdrant_store import QdrantVectorStore


COLLECTION_NAME = "enterprise_files"
INGESTION_VERSION = "1"
BATCH_SIZE = 16


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Enterprise Document Ingestion"
    )

    parser.add_argument(
        "--directory",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=160
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=32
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
        default="general"
    )

    parser.add_argument(
        "--language",
        choices=["en", "de", "unknown"],
        default="unknown"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Reindex unchanged documents."
    )

    parser.add_argument(
        "--prune",
        action="store_true",
        help="Remove indexed files missing from the directory."
    )

    args = parser.parse_args()

    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")

    if not 0 <= args.overlap < args.chunk_size:
        parser.error(
            "--overlap must be smaller than --chunk-size"
        )

    return args


def build_version_hash(
    content_hash: str,
    embedding_model: str,
    chunk_size: int,
    overlap: int,
    category: str,
    language: str
) -> str:

    configuration = {
        "content_hash": content_hash,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "category": category,
        "language": language,
        "ingestion_version": INGESTION_VERSION
    }

    serialized = json.dumps(
        configuration,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def read_existing_points(
    store: QdrantVectorStore,
    root_id: str
):

    grouped_points = defaultdict(list)
    highest_id = 0
    offset = None

    while True:

        points, offset = store.client.scroll(
            collection_name=store.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:

            payload = point.payload or {}

            if payload.get("root_id") != root_id:
                raise RuntimeError(
                    "The collection belongs to a different "
                    "document directory."
                )

            if not isinstance(point.id, int):
                raise RuntimeError(
                    "Expected integer point IDs."
                )

            source = payload.get("source")

            if not source:
                raise RuntimeError(
                    "Stored point has no source metadata."
                )

            highest_id = max(highest_id, point.id)

            grouped_points[source].append({
                "id": point.id,
                **payload
            })

        if offset is None:
            break

    return grouped_points, highest_id


def delete_points(
    store: QdrantVectorStore,
    point_ids: list[int]
):

    if not point_ids:
        return

    for start in range(0, len(point_ids), 256):

        store.client.delete(
            collection_name=store.collection_name,
            points_selector=models.PointIdsList(
                points=point_ids[start:start + 256]
            ),
            wait=True
        )


def version_is_complete(
    existing: list[dict],
    version_hash: str
) -> bool:

    if not existing:
        return False

    if any(
        point.get("version_hash") != version_hash
        for point in existing
    ):
        return False

    expected_count = existing[0].get("chunk_count")

    if expected_count != len(existing):
        return False

    return {
        point.get("chunk_index")
        for point in existing
    } == set(range(expected_count))


def main():

    args = parse_arguments()

    root = args.directory.resolve()

    project_root = Path(__file__).resolve().parent

    if root.is_relative_to(project_root):
        raise SystemExit(
            "Store source documents outside the public "
            "Git repository."
        )

    files = discover_documents(root)

    if not files:
        raise SystemExit(
            "No supported documents found. "
            "No database changes were made."
        )

    root_id = calculate_hash(
        str(root).encode("utf-8")
    )

    embedding_client = EmbeddingClient()

    chunker = DocumentChunker(
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )

    store = QdrantVectorStore(
        collection_name=COLLECTION_NAME,
        vector_size=1024
    )

    stats = {
        "indexed": 0,
        "updated": 0,
        "skipped": 0,
        "failed": 0,
        "chunks": 0,
        "removed_files": 0
    }

    print("\n--- DOCUMENT INGESTION ---")
    print(f"Directory: {root}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding model: {embedding_client.model}")
    print(f"Files discovered: {len(files)}")
    print(f"Chunk size: {args.chunk_size} words")
    print(f"Overlap: {args.overlap} words")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Category: {args.category}")
    print(f"Language: {args.language}")

    total_start = time.perf_counter()

    try:

        store.ensure_collection()

        store.ensure_payload_indexes([
            "source",
            "category",
            "language",
            "version_hash"
        ])

        existing_points, highest_id = (
            read_existing_points(store, root_id)
        )

        next_id = highest_id + 1
        discovered_sources = set()

        for path in files:

            source = path.relative_to(root).as_posix()
            discovered_sources.add(source)

            old_points = existing_points.get(
                source,
                []
            )

            print(f"\n--- {source} ---")

            try:

                raw_data = path.read_bytes()

                content_hash = calculate_hash(raw_data)

                version_hash = build_version_hash(
                    content_hash=content_hash,
                    embedding_model=embedding_client.model,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                    category=args.category,
                    language=args.language
                )

                if (
                    not args.force
                    and version_is_complete(
                        old_points,
                        version_hash
                    )
                ):

                    print("SKIPPED: Document unchanged.")
                    stats["skipped"] += 1
                    continue

                document = load_document(
                    path=path,
                    root_directory=root,
                    raw_data=raw_data
                )

                chunks = chunker.chunk_document(
                    document
                )

                if not chunks:
                    raise RuntimeError(
                        "No chunks generated."
                    )

                print(f"Extracted pages: {len(document.pages)}")
                print(f"Generated chunks: {len(chunks)}")

                records = []

                for chunk in chunks:

                    location = (
                        f"page {chunk.page_number}, "
                        if chunk.page_number is not None
                        else ""
                    )

                    records.append({
                        "id": next_id,
                        "title": (
                            f"{source} "
                            f"({location}"
                            f"chunk {chunk.chunk_index + 1})"
                        ),
                        "text": chunk.text,
                        "source": source,
                        "root_id": root_id,
                        "file_type": document.file_type,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "chunk_count": len(chunks),
                        "word_count": chunk.word_count,
                        "content_hash": content_hash,
                        "version_hash": version_hash,
                        "embedding_model": embedding_client.model,
                        "category": args.category,
                        "language": args.language
                    })

                    next_id += 1

                embedding_start = time.perf_counter()

                all_vectors = []

                for start in range(
                    0,
                    len(records),
                    BATCH_SIZE
                ):

                    batch = records[start:start + BATCH_SIZE]

                    vectors = embedding_client.embed_batch([
                        record["text"]
                        for record in batch
                    ])

                    all_vectors.extend(vectors)

                    print(
                        f"Embedded: "
                        f"{len(all_vectors)}/{len(records)}"
                    )

                embedding_time = (
                    time.perf_counter() - embedding_start
                )

                upload_start = time.perf_counter()

                for start in range(
                    0,
                    len(records),
                    BATCH_SIZE
                ):

                    store.upsert_documents(
                        documents=records[
                            start:start + BATCH_SIZE
                        ],
                        vectors=all_vectors[
                            start:start + BATCH_SIZE
                        ]
                    )

                # Remove old chunks only after all new
                # chunks have been uploaded successfully.

                delete_points(
                    store,
                    [
                        point["id"]
                        for point in old_points
                    ]
                )

                upload_time = (
                    time.perf_counter() - upload_start
                )

                if old_points:
                    stats["updated"] += 1
                    print("UPDATED: Previous version replaced.")

                else:
                    stats["indexed"] += 1
                    print("INDEXED: New document stored.")

                stats["chunks"] += len(records)

                print(
                    f"Embedding duration: "
                    f"{embedding_time:.3f} s"
                )

                print(
                    f"Database duration: "
                    f"{upload_time:.3f} s"
                )

            except Exception as error:

                stats["failed"] += 1
                print(f"FAILED: {error}")

        if args.prune and stats["failed"] == 0:

            missing_sources = (
                set(existing_points) - discovered_sources
            )

            for source in sorted(missing_sources):

                delete_points(
                    store,
                    [
                        point["id"]
                        for point in existing_points[source]
                    ]
                )

                stats["removed_files"] += 1

                print(
                    f"\nREMOVED: {source}"
                )

        elif args.prune:

            print(
                "\nPruning skipped because "
                "some documents failed."
            )

        print("\n--- INGESTION SUMMARY ---")

        for key, value in stats.items():
            print(f"{key}: {value}")

        print(f"Stored chunks: {store.count()}")

        print(
            f"Total duration: "
            f"{time.perf_counter() - total_start:.3f} s"
        )

    finally:

        store.close()

    if stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
