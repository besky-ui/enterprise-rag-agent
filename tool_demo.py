import argparse
import json
import time
from contextlib import contextmanager

from agent_tools.registry import build_registry
from agent_tools.runner import ToolRunner
from llm.tool_client import ToolCallingClient
from agent_telemetry import record_duration


@contextmanager
def open_runner(model: str = 'qwen2.5:7b', context: int = 4096,
                calculator_only: bool = False, *, rag_model: str | None = None,
                ollama_url: str = 'http://127.0.0.1:11434',
                qdrant_url: str = 'http://127.0.0.1:6333'):
    client = ToolCallingClient(model=model, base_url=ollama_url, temperature=0.0, context_window=context)
    store = None
    try:
        knowledge_handler = None
        if not calculator_only:
            from embeddings.embedding_client import EmbeddingClient
            from retrieval.qdrant_store import QdrantVectorStore
            from rag.pipeline import RAGPipeline
            from rag.policy_facts import vacation_facts

            store = QdrantVectorStore(collection_name='enterprise_documents', url=qdrant_url, vector_size=1024)
            if not store.client.collection_exists(collection_name=store.collection_name):
                raise RuntimeError('Index enterprise_documents first.')
            store.ensure_collection()
            if not store.count():
                raise RuntimeError('Collection is empty.')
            # Preserve the original single-model behavior unless explicitly configured.
            rag_client = client if not rag_model or rag_model == model else ToolCallingClient(
                model=rag_model, base_url=ollama_url, temperature=0.0, context_window=context)
            pipeline = RAGPipeline(embedding_client=EmbeddingClient(base_url=ollama_url), vector_store=store,
                                   llm_client=rag_client, retrieval_mode='hybrid',
                                   context_window=context)
            pipeline.prepare_retriever()

            def knowledge_handler(arguments):
                result = pipeline.ask(arguments.question)
                record_duration("rag_embedding", result.embedding_time)
                record_duration("rag_retrieval", result.retrieval_time)
                record_duration("rag_generation", result.generation_time)
                response = {'ok': True, 'answer': result.answer,
                            'sources': [{'id': s['id'], 'title': s['title']} for s in result.sources],
                            'reason': result.rejection_reason}
                # Keep extraction from the cited document separate from generated prose.
                if result.answer and not result.rejection_reason:
                    facts = vacation_facts(result.sources)
                    if facts is not None:
                        response['vacation_facts'] = facts
                return response

        registry = build_registry(knowledge_handler)
        yield ToolRunner(client, registry)
    finally:
        if store is not None:
            store.close()


def main():
    parser = argparse.ArgumentParser(description='Native Ollama Tool Calling Demo')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--calculator-only', action='store_true')
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    with open_runner(args.model, args.context, args.calculator_only) as runner:
        registry = runner.registry
        print('\n--- NATIVE TOOL CALLING DEMO ---')
        print(f'Model: {args.model}')
        print('Tools:', ', '.join(t['function']['name'] for t in registry.schemas()))
        print('Type exit to quit. Each question starts a new session.\n')
        while True:
            try:
                question = input('You: ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nSession ended.')
                break
            if question.lower() == 'exit':
                break
            if not question:
                continue
            try:
                start = time.perf_counter()
                result = runner.run(question)
                print('\n--- TOOL TRACE ---')
                print(json.dumps(result.trace, indent=2, ensure_ascii=False))
                print('\n--- FINAL ANSWER ---')
                print(result.answer or 'No final answer produced.')
                print(f'\nStatus: {result.status}')
                print(f'Tool calls: {len(result.trace)} | Outer LLM calls: {result.model_calls}')
                print(f'Total latency: {time.perf_counter() - start:.3f} s\n')
            except (RuntimeError, ValueError) as error:
                print(f'\nRequest failed: {error}\n')


if __name__ == '__main__':
    main()
