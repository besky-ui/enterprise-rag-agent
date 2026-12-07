import argparse

from embeddings.embedding_client import EmbeddingClient
from llm.ollama_client import OllamaClient
from retrieval.qdrant_store import QdrantVectorStore
from rag.pipeline import RAGPipeline, RAGResult
from rag.language import AMBIGUOUS_NUMBER_REASON


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Enterprise RAG Agent"
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:7b"
    )

    parser.add_argument(
        "--context",
        type=int,
        default=4096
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
        "--retrieval",
        choices=["dense", "hybrid"],
        default="hybrid"
    )

    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--answer-language", choices=["auto", "en", "de"], default="auto")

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

    if args.candidate_k < 1 or args.rrf_k < 1:
        parser.error("--candidate-k and --rrf-k must be positive")

    if args.retrieval == "hybrid" and args.top_k > args.candidate_k:
        parser.error("--top-k must not exceed --candidate-k in hybrid mode")

    return args


def print_document_scores(document: dict):
    if "rrf_score" in document:
        print(f"RRF score: {document['rrf_score']:.6f}")
        for mode in ("dense", "bm25"):
            score = document.get(f"{mode}_score")
            rank = document.get(f"{mode}_rank")
            label = "Cosine similarity" if mode == "dense" else "BM25 score"
            print(f"{label}: {score:.6f} (rank {rank})" if score is not None else f"{label}: N/A")
    elif "score" in document:
        print(f"Cosine similarity: {document['score']:.6f}")


def print_result(
    result: RAGResult,
    show_context: bool = False
):

    print("\n--- RETRIEVED DOCUMENTS ---\n")

    if not result.retrieved_documents:
        print("No documents retrieved.")

    context_ids = {document["id"] for document in result.context_documents}
    for rank, document in enumerate(
        result.retrieved_documents,
        start=1
    ):

        print(f"Rank {rank}: {document['title']}")
        print(f"Document ID: {document['id']}")
        print(f"Included in LLM context: {document['id'] in context_ids}")
        print_document_scores(document)

        if document.get("source"):
            print(f"File: {document['source']}")

        if document.get("page_number") is not None:
            print(f"Page: {document['page_number']}")

        if document.get("chunk_index") is not None:
            print(
                f"Chunk: {document['chunk_index'] + 1}"
            )

        if show_context:
            print(f"Content: {document['text']}")

        print()

    print("--- GENERATED ANSWER ---\n")

    if result.answer is None:

        if result.rejection_reason == AMBIGUOUS_NUMBER_REASON:
            print("What would you like to know about this number?")
        else:
            print("I cannot answer this question based on the available documents.")

        print(f"\nReason: {result.rejection_reason}")

    else:
        print(result.answer)

    print("\n--- SOURCES ---\n")

    if not result.sources:
        print("No sources cited.")

    for source in result.sources:

        print(f"[{source['id']}] {source['title']}")
        print_document_scores(source)
        print(f"Category: {source.get('category')}")
        print(f"Language: {source.get('language')}")

        if source.get("source"):
            print(f"File: {source['source']}")

        if source.get("page_number") is not None:
            print(f"Page: {source['page_number']}")

        if source.get("chunk_index") is not None:
            print(f"Chunk: {source['chunk_index'] + 1}")

        print()

    print("--- PERFORMANCE METRICS ---")

    print(
        f"Query embedding: "
        f"{result.embedding_time:.4f} s"
    )

    print(
        f"{result.retrieval_mode.capitalize()} retrieval (without embedding): "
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

    print(f"Context documents: {len(result.context_documents)}")
    print(f"Omitted by context budget: {len(result.retrieved_documents) - len(result.context_documents)}")
    print(f"Prompt budget (byte proxy): {result.prompt_bytes}/{result.prompt_budget}")
    print(f"Answer language target: {result.answer_language or 'auto/unknown'}")
    print(f"Language retries: {result.language_retries}")
    print(f"Cited sources: {len(result.sources)}")
    print(f"Answered: {result.answer is not None}\n")


def main():

    args = parse_arguments()

    embedding_client = EmbeddingClient()

    vector_store = QdrantVectorStore(
        collection_name=args.collection,
        vector_size=1024
    )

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
    print(f"Embedding model: {embedding_client.model}")
    print(f"Vector database: {vector_store.url}")
    print(f"Collection: {vector_store.collection_name}")
    print(f"Context window: {args.context}")
    print(f"Top-k: {args.top_k}")
    print(f"Retrieval: {args.retrieval}")
    print(f"Dense similarity threshold: {args.threshold}")
    if args.retrieval == "hybrid":
        print(f"Candidate-k: {args.candidate_k}")
        print(f"RRF k: {args.rrf_k}")
    print(f"Filters: {filters or 'None'}")

    try:

        if not vector_store.client.collection_exists(
            collection_name=args.collection
        ):

            raise RuntimeError(
                f"Collection does not exist: "
                f"{args.collection}. "
                "Index your documents first."
            )

        vector_store.ensure_collection()

        document_count = vector_store.count()

        if document_count == 0:

            raise RuntimeError(
                "The selected collection is empty."
            )

        print(f"Available points: {document_count}")

        pipeline = RAGPipeline(
            embedding_client=embedding_client,
            vector_store=vector_store,
            llm_client=llm_client,
            top_k=args.top_k,
            score_threshold=args.threshold,
            retrieval_mode=args.retrieval,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            context_window=args.context,
            answer_language=args.answer_language
        )

        if args.retrieval == "hybrid":
            print("Building BM25 index...")
            pipeline.prepare_retriever(filters)
            print("BM25 index ready.")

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
