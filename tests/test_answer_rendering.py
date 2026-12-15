"""Output quality and read-only routing tests; no live models or personal data."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent_graph.answer_rendering import (answer_language, localize_knowledge, task_list_plan,
                                         render_calculation, render_task_reads)
from agent_graph.supervisor import SupervisorAgent, classify, knowledge_response, annual_entitlement, vacation_retrieve, vacation_calculate
from rag.policy_facts import vacation_facts
from agent_tools.registry import build_registry
from agent_tools.task_store import TaskStore
from agent_tools.task_tools import register_task_tools

TASK = {'id': 1, 'title': 'Buy christmas presents', 'status': 'pending', 'priority': 'normal'}
QUESTION = 'Zeige mir alle meine offenen Aufgaben.'


def page(tasks, *, status='pending', more=False, after_id=0):
    return {'tool': 'list_tasks', 'arguments': {'status': status, 'after_id': after_id},
            'result': {'ok': True, 'tasks': tasks, 'has_more': more, 'next_after_id': 1 if more else None}}


class AnswerTests(unittest.TestCase):
    def test_exact_task_title_and_status_in_german(self):
        answer, status = render_task_reads(QUESTION, [page([TASK])])
        self.assertEqual(status, 'completed')
        self.assertIn('Buy christmas presents (ID 1)', answer)
        self.assertIn('Status: ausstehend', answer)
        self.assertIn('Priorität: normal', answer)
        self.assertNotIn('Weihnachten', answer)
        self.assertNotIn('erstellt', answer)

    def test_missing_read_is_not_empty_success(self):
        for trace in ([], [{'tool': 'list_tasks', 'result': {'ok': False}}]):
            answer, status = render_task_reads(QUESTION, trace)
            self.assertEqual(status, 'abstained')
            self.assertNotIn('keine Aufgaben gefunden', answer)

    def test_partial_pages_and_empty_page(self):
        for trace in ([page([TASK], more=True)], [page([TASK], after_id=3)]):
            self.assertIn('Ausschnitt', render_task_reads(QUESTION, trace)[0])
        answer, status = render_task_reads(QUESTION, [page([])])
        self.assertEqual(status, 'completed')
        self.assertIn('keine Aufgaben gefunden', answer)

    def test_partial_failure_and_wrong_filter(self):
        answer, status = render_task_reads(QUESTION, [page([TASK]), page([TASK], status='done')])
        self.assertEqual(status, 'abstained')
        self.assertIn('Nicht alle Abfragen', answer)
        self.assertEqual(render_task_reads(QUESTION, [page([TASK], status='done')])[1], 'abstained')

    def test_get_and_english(self):
        result = {'tool': 'get_task', 'result': {'ok': True, 'task': TASK}}
        answer, status = render_task_reads('Show my task.', [result])
        self.assertIn('Buy christmas presents', answer)
        self.assertIn('Priority: normal', answer)
        self.assertEqual(status, 'completed')

    def test_open_tasks_plan_no_compound_requests(self):
        self.assertEqual(task_list_plan(QUESTION), ('pending', 'in_progress'))
        self.assertEqual(task_list_plan('Zeige mir alle meine abgeschlossenen Aufgaben.'), ('done',))
        self.assertEqual(task_list_plan('Zeige mir alle meine Aufgaben.'), (None,))
        self.assertIsNone(task_list_plan(QUESTION + ' Lösche sie.'))
        self.assertIsNone(task_list_plan('Zeige mir alle offenen Aufgaben mit hoher Priorität.'))
        client = Mock()
        self.assertEqual(classify(client, QUESTION).route, 'tasks')
        client.chat_structured.assert_not_called()

    def test_calculator_swiss_number_and_actual_trace(self):
        trace = [{'tool': 'calculate', 'arguments': {'operation': 'multiply', 'a': 847, 'b': 293},
                  'result': {'ok': True, 'result': 248171.0}}]
        self.assertEqual(answer_language('Was ist 847 mal 293?'), 'de')
        self.assertIn('847 × 293 = 248’171', render_calculation('Was ist 847 mal 293?', trace))
        self.assertIn('248,171', render_calculation('What is 847 times 293?', trace))
        self.assertIsNone(render_calculation('Was ist 847 mal 293?', trace * 2))
        trace[0]['result']['ok'] = False
        self.assertIsNone(render_calculation('Was ist 847 mal 293?', trace))

    def test_localize_only_known_remote_work_policy(self):
        answer = 'Bis zu drei Tage pro Woche mit Zustimmung des Supervisors.'
        question = 'Dürfen Mitarbeitende im Homeoffice arbeiten?'
        sources = [{'id': 3, 'title': 'Remote Work Policy'}]
        self.assertIn('der vorgesetzten Person', localize_knowledge(answer, question, sources))
        self.assertEqual(localize_knowledge(answer, question, [{'id': 9, 'title': 'Other'}]), answer)
        r = knowledge_response(build_registry(lambda _: {'ok': True, 'answer': answer, 'sources': sources, 'reason': None}), question)
        self.assertIn('der vorgesetzten Person', r['answer'])
        self.assertIn('[3]', r['answer'])  # CLI and evaluation retain citations

    def test_policy_extraction_is_grounded_and_not_hardcoded(self):
        doc = {'id': 2, 'title': 'Vacation Policy', 'text': 'Employees receive 31 paid vacation days per year. Holiday requests must be approved by their manager.'}
        self.assertEqual(vacation_facts([doc]), {'annual_days': 31, 'manager_approval': True})
        self.assertEqual(vacation_facts([{**doc, 'text': 'Employees receive 25 paid vacation days per year.'}]), {'annual_days': 25, 'manager_approval': False})
        for bad in ([{**doc, 'id': 3}], [{**doc, 'text': doc['text'] + ' Different rules apply.'}], [doc, {'id': 3}], []):
            self.assertIsNone(vacation_facts(bad))

    def test_detailed_policy_answer_and_workflow_entitlement(self):
        policy = {'ok': True, 'answer': 'Employees have 31 days. Requests must be approved.',
                  'sources': [{'id': 2, 'title': 'Vacation Policy'}], 'reason': None,
                  'vacation_facts': {'annual_days': 31, 'manager_approval': True}}
        self.assertEqual(annual_entitlement(policy), 31)
        result = knowledge_response(build_registry(lambda _: policy), 'Wie viele bezahlte Ferientage stehen mir pro Jahr zu?')
        self.assertIn('31 bezahlte Ferientage', result['answer'])
        self.assertIn('Feriengesuche müssen von der vorgesetzten Person genehmigt werden', result['answer'])
        self.assertIn('[2]', result['answer'])
        self.assertIsNone(annual_entitlement({**policy, 'vacation_facts': {'annual_days': True, 'manager_approval': True}}))
        self.assertIsNone(annual_entitlement({**policy, 'answer': None}))

    def test_german_vacation_workflow_and_compound_rejection(self):
        question = 'Wie viele Ferientage habe ich noch, wenn ich bereits 8 Tage bezogen habe?'
        client = Mock()
        decision = classify(client, question)
        self.assertEqual((decision.route, decision.used_days), ('vacation_retrieve', 8))
        client.chat_structured.assert_not_called()
        policy = {'ok': True, 'answer': '25', 'sources': [{'id': 2, 'title': 'Vacation Policy'}]}
        registry = build_registry(lambda _: policy)
        state = {'question': question, 'trace': [], 'node_path': [], 'used_days': 8}
        state.update(vacation_retrieve(registry, state))
        state.update(vacation_calculate(registry, state))
        self.assertEqual(state['status'], 'completed')
        self.assertIn('noch 17 Tage', state['answer'])
        self.assertIn('nicht einem verifizierten persönlichen Feriensaldo', state['answer'])
        self.assertEqual([r['tool'] for r in state['trace']], ['search_company_knowledge', 'calculate'])
        self.assertEqual(classify(client, question.replace('8 Tage', '999 Tage')).route, 'clarify')

    @unittest.skipUnless(importlib.util.find_spec('langgraph'), 'LangGraph not installed')
    def test_graph_open_tasks_deterministic_and_no_writes(self):
        with tempfile.TemporaryDirectory() as d:
            store = TaskStore(Path(d) / 'tasks.db')
            a = store.create('Buy christmas presents', 'normal')
            b = store.create('Review report', 'high')
            c = store.create('Finished task', 'low')
            store.update(b['id'], b['version'], status='in_progress')
            store.update(c['id'], c['version'], status='done')
            before = store.list(limit=20)
            registry, client = build_registry(), Mock()
            register_task_tools(registry, store)
            result = SupervisorAgent(client, registry).run(QUESTION)
            self.assertEqual(result['status'], 'completed')
            self.assertIn(a['title'], result['answer'])
            self.assertIn(b['title'], result['answer'])
            self.assertNotIn(c['title'], result['answer'])
            self.assertEqual([x['arguments']['status'] for x in result['trace']], ['pending', 'in_progress'])
            self.assertEqual(store.list(limit=20), before)
            client.chat_structured.assert_not_called()
            client.chat_with_tools.assert_not_called()


if __name__ == '__main__':
    unittest.main()
