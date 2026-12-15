"""Configuration and wiring regressions; no real databases, network or models."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import requests
from agent_api.config import AgentConfig
from agent_api.preflight import check


class ConfigTests(unittest.TestCase):
    def test_defaults_preserve_single_model(self):
        c = AgentConfig.from_env({})
        self.assertEqual(c.agent_model, 'qwen2.5:7b')
        self.assertEqual(c.rag_model, c.agent_model)
        self.assertEqual(c.context, 4096)

    def test_role_override_and_network(self):
        c = AgentConfig.from_env({'ENTERPRISE_MODEL':'qwen2.5:7b',
            'ENTERPRISE_RAG_MODEL':'qwen3:4b-instruct', 'ENTERPRISE_OLLAMA_URL':'http://host.docker.internal:11434/',
            'ENTERPRISE_QDRANT_URL':'http://qdrant:6333', 'ENTERPRISE_CONTEXT':'4096'})
        self.assertEqual(c.rag_model, 'qwen3:4b-instruct')
        self.assertEqual(c.ollama_url, 'http://host.docker.internal:11434')
        self.assertEqual(c.qdrant_url, 'http://qdrant:6333')

    def test_rag_follows_agent_override(self):
        c = AgentConfig.from_env({'ENTERPRISE_MODEL':'llama3.1:8b'})
        self.assertEqual(c.rag_model, 'llama3.1:8b')

    def test_invalid_settings(self):
        for key, value in [('ENTERPRISE_CONTEXT','2047'),('ENTERPRISE_CONTEXT','abc'),
            ('ENTERPRISE_CONTEXT','32769'),('ENTERPRISE_MODEL',''),('ENTERPRISE_RAG_MODEL','bad name'),
            ('ENTERPRISE_OLLAMA_URL','file:///tmp/a'),('ENTERPRISE_QDRANT_URL','http://user:pass@host'),
            ('ENTERPRISE_QDRANT_URL','http://qdrant:0'),('ENTERPRISE_QDRANT_URL','http://qdrant/path')]:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                AgentConfig.from_env({key:value})


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.config = AgentConfig.from_env({'ENTERPRISE_RAG_MODEL':'qwen3:4b-instruct'})
        self.models = ['qwen2.5:7b','qwen3:4b-instruct','qwen3-embedding:0.6b']
        self.info = {'result':{'points_count':7,'config':{'params':{'vectors':{'size':1024,'distance':'Cosine'}}}}}

    def get(self, url, **kw):
        self.assertEqual(kw, {'timeout':5,'allow_redirects':False})
        data = {'models':[{'name':m} for m in self.models]} if url.endswith('/api/tags') else self.info
        return SimpleNamespace(status_code=200, json=lambda: data)

    def test_healthy_preflight(self):
        self.assertEqual(check(self.config, self.get), [])

    def test_missing_model_and_bad_collection(self):
        self.models.remove('qwen3:4b-instruct')
        self.info['result']['points_count'] = 0
        self.info['result']['config']['params']['vectors']['size'] = 512
        errors = check(self.config, self.get)
        self.assertEqual(len(errors),3)
        self.assertTrue(any('qwen3:4b-instruct' in e for e in errors))

    def test_unreachable_endpoints(self):
        self.assertEqual(len(check(self.config, Mock(side_effect=requests.ConnectionError('private')))), 2)


class WiringTests(unittest.TestCase):
    def test_single_and_split_clients(self):
        import tool_demo
        for rag_model in ('qwen2.5:7b','qwen3:4b-instruct'):
            with self.subTest(rag_model=rag_model):
                client_factory = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
                store_factory, embedding_factory, pipeline_factory = Mock(), Mock(), Mock()
                store = store_factory.return_value
                store.client.collection_exists.return_value = True
                store.count.return_value = 7
                modules = {}
                for name, symbol, obj in [('embeddings.embedding_client','EmbeddingClient',embedding_factory),
                    ('retrieval.qdrant_store','QdrantVectorStore',store_factory),('rag.pipeline','RAGPipeline',pipeline_factory)]:
                    mod = ModuleType(name)
                    setattr(mod,symbol,obj)
                    modules[name] = mod
                with patch.dict(sys.modules, modules), patch.object(tool_demo,'ToolCallingClient',client_factory):
                    with tool_demo.open_runner('qwen2.5:7b',4096,rag_model=rag_model,
                        ollama_url='http://ollama:11434',qdrant_url='http://qdrant:6333') as runner:
                        self.assertEqual(runner.client.model,'qwen2.5:7b')
                        self.assertEqual(pipeline_factory.call_args.kwargs['llm_client'].model,rag_model)
                        self.assertEqual(pipeline_factory.call_args.kwargs['llm_client'].base_url,'http://ollama:11434')
                        self.assertEqual(client_factory.call_count,1 if rag_model=='qwen2.5:7b' else 2)
                        self.assertEqual(store_factory.call_args.kwargs['url'],'http://qdrant:6333')
                        embedding_factory.assert_called_once_with(base_url='http://ollama:11434')
                    store.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
