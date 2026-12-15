"""Quality regressions: no live models, no real task databases."""
import importlib.util
import unittest
from unittest.mock import Mock

from agent_graph.supervisor import knowledge_response, annual_entitlement, SupervisorAgent, RouteDecision
from agent_api.service import AgentService
from agent_tools.registry import build_registry
from rag.pipeline import RAGPipeline
from rag.schemas import GroundedAnswer

POLICY = {'ok': True, 'answer': 'Employees receive 25 paid vacation days per year.',
          'sources': [{'id': 2, 'title': 'Vacation Policy'}], 'reason': None}


class KnowledgeQualityTests(unittest.TestCase):
    def test_exact_rag_answer_and_citations(self):
        handler = Mock(return_value=POLICY)
        result = knowledge_response(build_registry(handler), 'Vacation entitlement?')
        self.assertEqual(result['answer'], POLICY['answer'] + '\n\n[2]')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['specialist_path'], ['retrieve', 'validate', 'render'])
        self.assertEqual(len(result['trace']), 1)
        self.assertEqual(handler.call_args.args[0].question, 'Vacation entitlement?')
        handler.assert_called_once()

    def test_no_answer_or_failed_tool_abstains(self):
        for data in ({**POLICY, 'answer': None}, {**POLICY, 'reason': 'missing'},
                     {**POLICY, 'answer': ' '}, {**POLICY, 'sources': []}, {'ok': False}):
            with self.subTest(data=data):
                result = knowledge_response(build_registry(lambda a: data), 'Salary?')
                self.assertIn(result['status'], ('failed', 'abstained'))
                self.assertNotIn('[2]', result['answer'])
                self.assertNotIn('25', result['answer'])

    def test_invalid_source_ids_rejected(self):
        for source in ({'id': True, 'title': 'x'}, {'id': '2', 'title': 'x'}, {'id': 2, 'title': ''}):
            with self.subTest(source=source):
                result = knowledge_response(build_registry(lambda a: {**POLICY, 'sources': [source]}), 'Policy?')
                self.assertEqual(result['status'], 'abstained')

    def test_citations_deduplicated(self):
        result = knowledge_response(build_registry(lambda a: {**POLICY, 'sources': POLICY['sources'] * 2}), 'Policy?')
        self.assertEqual(result['answer'].count('[2]'), 1)

    def test_api_does_not_expose_rejected_sources(self):
        bad = {**POLICY, 'sources': [{'id': 2, 'title': 'Vacation Policy'}, {'id': True, 'title': 'Invalid'}]}
        result = knowledge_response(build_registry(lambda a: bad), 'Policy?')
        supervisor = Mock()
        supervisor.run.return_value = {**result, 'route': 'knowledge', 'node_path': [], 'approval_thread': None}
        self.assertEqual(AgentService(supervisor, Mock(), Mock()).query('Policy?')['sources'], [])

    def test_entitlement_complete_sentence(self):
        for prefix in ('Employees receive', 'You get', 'You are entitled to'):
            self.assertEqual(annual_entitlement({**POLICY, 'answer': prefix + ' 25 paid vacation days per year.'}), 25)
        self.assertIsNone(annual_entitlement({**POLICY, 'answer': 'You get 25 or 30 days.'}))

    def test_missing_tool_fails_closed(self):
        result = knowledge_response(build_registry(), 'Company policy?')
        self.assertEqual(result['status'], 'failed')

    @unittest.skipUnless(importlib.util.find_spec('langgraph'), 'LangGraph not installed')
    def test_graph_knowledge_no_extra_model_call(self):
        client = Mock()
        client.chat_structured.return_value = RouteDecision(route='knowledge')
        result = SupervisorAgent(client, build_registry(lambda a: POLICY)).run('Vacation entitlement?')
        self.assertEqual(result['node_path'], ['supervisor', 'knowledge', 'finalize'])
        self.assertEqual(result['status'], 'completed')
        self.assertIn('[2]', result['answer'])
        client.chat_structured.assert_called_once()
        client.chat_with_tools.assert_not_called()


class RAGQualityTests(unittest.TestCase):
    def setUp(self):
        self.embedding = Mock()
        self.embedding.embed_query.return_value = [1.0]
        self.store = Mock()
        self.store.search.return_value = [{'id': 2, 'title': 'Vacation Policy', 'text': POLICY['answer']}]
        self.llm = Mock(context_window=4096)
        self.pipeline = RAGPipeline(self.embedding, self.store, self.llm)

    def test_repair_inconsistent_abstention(self):
        self.llm.chat_structured.side_effect = [GroundedAnswer(answer=None, source_ids=[2]), GroundedAnswer(answer=None, source_ids=[])]
        result = self.pipeline.ask('What is the salary?')
        self.assertIsNone(result.answer)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.validation_retries, 1)
        self.embedding.embed_query.assert_called_once()
        self.assertLessEqual(result.prompt_bytes, result.prompt_budget)

    def test_repair_wrong_reference(self):
        self.llm.chat_structured.side_effect = [GroundedAnswer(answer=POLICY['answer'], source_ids=[99]), GroundedAnswer(answer=POLICY['answer'], source_ids=[2])]
        result = self.pipeline.ask('How many vacation days?')
        self.assertEqual(result.validation_retries, 1)
        self.assertEqual([s['id'] for s in result.sources], [2])

    def test_shared_retry_budget(self):
        self.llm.chat_structured.side_effect = [GroundedAnswer(answer=None, source_ids=[2]), GroundedAnswer(answer='Sie haben 25 bezahlte Ferientage pro Jahr.', source_ids=[2])]
        with self.assertRaisesRegex(RuntimeError, 'language still mismatches'):
            self.pipeline.ask('How many vacation days?')
        self.assertEqual(self.llm.chat_structured.call_count, 2)

    def test_invalid_repair_not_accepted(self):
        self.llm.chat_structured.return_value = GroundedAnswer(answer='25 days.', source_ids=[99])
        with self.assertRaisesRegex(RuntimeError, 'Invalid source ID'):
            self.pipeline.ask('How many vacation days?')
        self.assertEqual(self.llm.chat_structured.call_count, 2)

    def test_no_retry_on_transport_error(self):
        self.llm.chat_structured.side_effect = RuntimeError('Transport failed')
        with self.assertRaisesRegex(RuntimeError, 'Transport failed'):
            self.pipeline.ask('How many vacation days?')
        self.llm.chat_structured.assert_called_once()


if __name__ == '__main__':
    unittest.main()
