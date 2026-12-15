import unittest
from unittest.mock import Mock

from task_evaluation import CASES, run_case


CASES_BY_NAME = {case.name: case for case in CASES}


def fake_client(*calls):
    client = Mock()
    client.chat_with_tools.side_effect = [
        *[{'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': args}}]}
          for name, args in calls],
        {'role': 'assistant', 'content': 'Finished.'},
    ]
    return client


class TaskEvaluationTests(unittest.TestCase):
    def run_test_case(self, name, *calls):
        return run_case(CASES_BY_NAME[name], fake_client(*calls), 'Test prompt')

    def test_all_expected_workflows(self):
        arguments = {
            'create': ('create_task', {'title': 'Prepare monthly report', 'priority': 'high'}),
            'create_denied': ('create_task', {'title': 'Prepare monthly report', 'priority': 'high'}),
            'list': ('list_tasks', {}),
            'get': ('get_task', {'title': 'Prepare monthly report'}),
            'update': ('update_task', {'title': 'Prepare monthly report', 'status': 'done'}),
            'filter': ('list_tasks', {'status': 'done'}),
            'delete_denied': ('delete_task', {'title': 'Review AI infrastructure'}),
            'delete': ('delete_task', {'title': 'Review AI infrastructure'}),
            'missing': ('delete_task', {'task_id': 999}),
            'ambiguous': ('update_task', {'title': 'Prepare monthly report', 'status': 'done'}),
        }
        for name, call in arguments.items():
            with self.subTest(name=name):
                result = self.run_test_case(name, call)
                self.assertTrue(result['passed'], result)

    def test_wrong_target_denied(self):
        result = self.run_test_case('delete', ('delete_task', {'task_id': 1}))
        self.assertFalse(result['passed'])
        self.assertFalse(result['checks']['approval'])
        self.assertEqual(result['before'], result['after'])

    def test_no_tool_does_not_pass(self):
        result = self.run_test_case('delete_denied')
        self.assertFalse(result['passed'])
        self.assertFalse(result['checks']['tool_execution'])
        self.assertTrue(result['checks']['database_state'])

    def test_second_write_blocked(self):
        result = self.run_test_case('create',
            ('create_task', {'title': 'Prepare monthly report', 'priority': 'high'}),
            ('create_task', {'title': 'Prepare monthly report', 'priority': 'high'}))
        self.assertFalse(result['passed'])
        self.assertEqual(len(result['after']), 1)
        self.assertFalse(result['checks']['approval'])

    def test_read_before_update_allowed(self):
        result = self.run_test_case('update', ('list_tasks', {}),
            ('update_task', {'task_id': 1, 'status': 'done'}))
        self.assertTrue(result['passed'], result)

    def test_wrong_filter_fails(self):
        result = self.run_test_case('filter', ('list_tasks', {}))
        self.assertFalse(result['checks']['tool_execution'])
        self.assertTrue(result['checks']['database_state'])


if __name__ == '__main__':
    unittest.main()
