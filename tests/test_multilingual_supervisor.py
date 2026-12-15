"""Focused bilingual routing and rendering regressions, with no live model."""
import importlib.util
import unittest
from unittest.mock import Mock

from agent_graph.supervisor import classify, knowledge_response, RouteDecision, SupervisorAgent
from agent_tools.registry import build_registry

DE = 'Wie viele bezahlte Ferientage stehen mir pro Jahr zu?'
EN = 'How many vacation days does an employee get?'
POLICY = {'ok': True, 'answer': '25', 'sources': [{'id': 2, 'title': 'Vacation Policy'}], 'reason': None}


class MultilingualSupervisorTests(unittest.TestCase):
    def test_annual_policy_routes_in_both_languages(self):
        client = Mock()
        for question in (DE, EN, 'Wie viele bezahlte Urlaubstage stehen mir pro Jahr zu?',
                         'How many paid vacation days do employees receive per year?'):
            with self.subTest(question=question):
                self.assertEqual(classify(client, question), RouteDecision(route='knowledge'))
        client.chat_structured.assert_not_called()

    def test_compound_personal_adjustment_and_other_questions_use_classifier(self):
        client = Mock()
        client.chat_structured.return_value = RouteDecision(route='clarify')
        for question in (DE + ' Lösche auch Aufgabe 1.', DE[:-1] + ' inklusive Übertrag?',
                         'Wie viele Ferientage habe ich noch in meinem HR-Konto?',
                         EN[:-1] + ' including carryover?', 'Dürfen wir im Homeoffice arbeiten?'):
            with self.subTest(question=question):
                self.assertEqual(classify(client, question).route, 'clarify')
        self.assertEqual(client.chat_structured.call_count, 5)

    def test_german_numeric_answer_and_original_query(self):
        handler = Mock(return_value=POLICY)
        result = knowledge_response(build_registry(handler), DE)
        self.assertEqual(result['status'], 'completed')
        self.assertIn('25 bezahlte Ferientage', result['answer'])
        self.assertIn('[2]', result['answer'])
        self.assertEqual(handler.call_args.args[0].question, DE)
        handler.assert_called_once()

    def test_english_numeric_answer_is_not_hardcoded(self):
        result = knowledge_response(build_registry(lambda a: {**POLICY, 'answer': '31'}), EN)
        self.assertIn('31 paid vacation days per year', result['answer'])
        self.assertIn('[2]', result['answer'])

    def test_other_sources_and_other_questions_not_expanded(self):
        for question, data in ((DE, {**POLICY, 'sources': [{'id': 3, 'title': 'Remote Work Policy'}]}),
                               ('How many days are in the policy?', POLICY),
                               (DE, {**POLICY, 'answer': '25 or 30'})):
            with self.subTest(question=question, data=data):
                result = knowledge_response(build_registry(lambda a: data), question)
                self.assertNotIn('bezahlte Ferientage', result['answer'])
                self.assertNotIn('paid vacation days per year', result['answer'])

    def test_no_evidence_still_abstains(self):
        for data in ({**POLICY, 'sources': []}, {**POLICY, 'answer': None}, {**POLICY, 'reason': 'missing'}):
            result = knowledge_response(build_registry(lambda a: data), DE)
            self.assertEqual(result['status'], 'abstained')
            self.assertNotIn('25', result['answer'])
            self.assertNotIn('[2]', result['answer'])
            self.assertIn('nicht', result['answer'])

    def test_german_clarification(self):
        state = {'question': 'Wie kann ich meine Aufgaben und Richtlinien ändern?', 'node_path': ['supervisor']}
        result = SupervisorAgent.clarify_node(state)
        self.assertIn('Bitte präzisiere', result['answer'])
        self.assertEqual(result['status'], 'clarification_required')

    @unittest.skipUnless(importlib.util.find_spec('langgraph'), 'LangGraph not installed')
    def test_graph_german_knowledge_route(self):
        client, handler = Mock(), Mock(return_value=POLICY)
        result = SupervisorAgent(client, build_registry(handler)).run(DE)
        self.assertEqual(result['route'], 'knowledge')
        self.assertEqual(result['node_path'], ['supervisor', 'knowledge', 'finalize'])
        self.assertIn('25 bezahlte Ferientage', result['answer'])
        self.assertEqual([t['tool'] for t in result['trace']], ['search_company_knowledge'])
        client.chat_structured.assert_not_called()
        client.chat_with_tools.assert_not_called()


if __name__ == '__main__':
    unittest.main()
