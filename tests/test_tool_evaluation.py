import unittest

from agent_tools.runner import ToolRun
from tool_evaluation import CASES, assess, contains_number


class ToolEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.remaining = next(case for case in CASES if case.name == 'remaining')
        self.knowledge = {'tool': 'search_company_knowledge', 'arguments': {'question': 'Annual allowance?'},
                          'result': {'ok': True, 'answer': '25', 'sources': [{'id': 2}]}}
        self.calc = {'tool': 'calculate', 'arguments': {'operation': 'subtract', 'a': 25, 'b': 8},
                     'result': {'ok': True, 'result': 17.0}}

    def test_valid_sequence(self):
        checks = assess(self.remaining, ToolRun('17 days [2]', [self.knowledge, self.calc], 'completed', 3))
        self.assertTrue(all(checks.values()))

    def test_correct_number_without_tools_fails(self):
        checks = assess(self.remaining, ToolRun('17 days [2]', [], 'completed', 1))
        self.assertFalse(checks['tool_sequence'])
        self.assertFalse(checks['execution'])
        self.assertFalse(checks['knowledge_source'])

    def test_wrong_calculator_arguments_fail(self):
        self.calc['arguments']['b'] = 7
        checks = assess(self.remaining, ToolRun('17 days [2]', [self.knowledge, self.calc], 'completed', 3))
        self.assertFalse(checks['execution'])

    def test_missing_final_citation(self):
        checks = assess(self.remaining, ToolRun('17 days', [self.knowledge, self.calc], 'completed', 3))
        self.assertFalse(checks['final_citation'])
        self.assertTrue(checks['knowledge_source'])

    def test_number_matching(self):
        self.assertTrue(contains_number('248,171.', 248171))
        self.assertFalse(contains_number('117 days', 17))
        self.assertFalse(contains_number('-17 days', 17))


if __name__ == '__main__':
    unittest.main()
