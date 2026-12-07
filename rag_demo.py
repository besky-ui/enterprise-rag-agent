
import argparse

from embeddings.embedding_client import EmbeddingClient
from llm.ollama_client import OllamaClient
from retrieval.qdrant_store import QdrantVectorStore
from rag.pipeline import RAGPipeline, RAGResult


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Enterprise RAG Agent"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5:7b"
    )

    parser.add_argument(
        "--context",
        type=int,
        default=4096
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
        "--show-context",
        action="store_true"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if not -1.0 <= args.threshold <= 1.0:
        parser.error(
            "--threshold must be between -1 and 1"
        )

    if args.context < 512:
        parser.error("--context must be at least 512")

    return args


def print_result(
    result: RAGResult,
    show_context: bool = False
):

    print("\n--- RETRIEVED DOCUMENTS ---\n")

    if not result.retrieved_documents:

        print("No documents retrieved.")

    for rank, document in enumerate(
        result.retrieved_documents,
        start=1
    ):

        print(
            f"Rank {rank}: "
            f"{document['title']}"
        )

        print(
            f"Document ID: {document['id']}"
        )

        print(
            f"Similarity: "
            f"{document['score']:.6f}"
        )

        if show_context:

            print(
                f"Content: {document['text']}"
            )

        print()

    print("--- GENERATED ANSWER ---\n")

    if result.answer is None:

        print(
            "I cannot answer this question based "
            "on the available documents."
        )

        print(
            f"\nReason: {result.rejection_reason}"
        )

    else:

        print(result.answer)

    print("\n--- SOURCES ---\n")

    if not result.sources:

        print("No sources cited.")

    for source in result.sources:

        print(
            f"[{source['id']}] "
            f"{source['title']}"
        )

        print(
            f"Similarity: "
            f"{source['score']:.6f}"
        )

        print(
            f"Category: {source.get('category')}"
        )

        print(
            f"Language: {source.get('language')}"
        )

        print()

    print("\n--- PERFORMANCE METRICS ---")

    print(
        f"Query embedding: "
        f"{result.embedding_time:.4f} s"
    )

    print(
        f"Vector retrieval: "
        f"{result.retrieval_time:.4f} s"
    )

    print(
        f"LLM generation: "
        f"{result.generation_time:.4f} s"
    )

    print(
        f"Total duration: "
        f"{result.total_time:.4f} s"
    )

    print(
        f"Retrieved documents: "
        f"{len(result.retrieved_documents)}"
    )

    print(
        f"Cited sources: {len(result.sources)}"
    )

    print(
        f"Answered: {result.answer is not None}\n"
    )


def main():

    args = parse_arguments()

    embedding_client = EmbeddingClient()

    vector_store = QdrantVectorStore()

    llm_client = OllamaClient(
        model=args.model,
        temperature=0.0,
        context_window=args.context
    )

    filters = {}

    if args.category:
        filters["category"] = args.category

    if args.language:
        filters["language"] = args.language

    print("\n--- ENTERPRISE RAG AGENT ---")
    print(f"LLM: {llm_client.model}")

    print(
        f"Embedding model: {embedding_client.model}"
    )

    print(
        f"Vector database: {vector_store.url}"
    )

    print(
        f"Collection: {vector_store.collection_name}"
    )

    print(f"Context window: {args.context}")
    print(f"Top-k: {args.top_k}")
    print(f"Similarity threshold: {args.threshold}")
    print(f"Filters: {filters or 'None'}")

    try:

        vector_store.ensure_collection()

        document_count = vector_store.count()

        if document_count == 0:

            raise RuntimeError(
                "The document collection is empty. "
                "Run qdrant_demo.py --reindex first."
            )

        print(
            f"Available documents: {document_count}"
        )

        pipeline = RAGPipeline(
            embedding_client=embedding_client,
            vector_store=vector_store,
            llm_client=llm_client,
            top_k=args.top_k,
            score_threshold=args.threshold
        )

        print("\nType 'exit' to quit.\n")

        while True:

            try:

                question = input("You: ").strip()

            except (KeyboardInterrupt, EOFError):

                print("\nSession ended.")
                break

            if question.lower() == "exit":

                print("Session ended.")
                break

            if not question:
                continue

            try:

                result = pipeline.ask(
                    question=question,
                    filters=filters
                )

                print_result(
                    result=result,
                    show_context=args.show_context
                )

            except KeyboardInterrupt:

                print("\nGeneration interrupted.\n")

            except Exception as error:

                print(f"\nRAG request failed: {error}\n")

    finally:

        vector_store.close()


if __name__ == "__main__":
    main()
