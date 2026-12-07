import argparse
import json
import time

from agent_tools.registry import build_registry
from agent_tools.runner import ToolRunner
from llm.tool_client import ToolCallingClient


def main():
    parser = argparse.ArgumentParser(description='Native Ollama Tool Calling Demo')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--calculator-only', action='store_true')
    args = parser.parse_args()
    if args.context < 2048:
        parser.error('--context must be at least 2048')
    client = ToolCallingClient(model=args.model, temperature=0.0, context_window=args.context)
    store = None
    try:
        knowledge_handler = None
        if not args.calculator_only:
            from embeddings.embedding_client import EmbeddingClient
            from retrieval.qdrant_store import QdrantVectorStore
            from rag.pipeline import RAGPipeline

            store = QdrantVectorStore(collection_name='enterprise_documents', vector_size=1024)
            if not store.client.collection_exists(collection_name=store.collection_name):
                raise RuntimeError('Index enterprise_documents first.')
            store.ensure_collection()
            if not store.count():
                raise RuntimeError('Collection is empty.')
            pipeline = RAGPipeline(embedding_client=EmbeddingClient(), vector_store=store,
                                   llm_client=client, retrieval_mode='hybrid',
                                   context_window=args.context)
            pipeline.prepare_retriever()

            def knowledge_handler(arguments):
                result = pipeline.ask(arguments.question)
                return {'ok': True, 'answer': result.answer,
                        'sources': [{'id': s['id'], 'title': s['title']} for s in result.sources],
                        'reason': result.rejection_reason}

        registry = build_registry(knowledge_handler)
        runner = ToolRunner(client, registry)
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
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    main()
