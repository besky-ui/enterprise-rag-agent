import unittest
from copy import deepcopy
from unittest.mock import Mock

from agent_tools.registry import build_registry
from agent_tools.runner import ToolRunner


def call(name='calculate', arguments=None):
    if arguments is None:
        arguments = {'operation': 'multiply', 'a': 6, 'b': 7}
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': name, 'arguments': arguments}}]}


class ToolCallingTests(unittest.TestCase):
    def setUp(self):
        self.registry = build_registry()

    def test_calculation(self):
        self.assertEqual(self.registry.execute('calculate', {'operation': 'multiply', 'a': 6, 'b': 7}), {'ok': True, 'result': 42.0})

    def test_unknown_tool(self):
        self.assertFalse(self.registry.execute('shell', {})['ok'])

    def test_invalid_arguments(self):
        self.assertFalse(self.registry.execute('calculate', {'operation': 'multiply', 'a': '6', 'b': 7})['ok'])
        self.assertFalse(self.registry.execute('calculate', {'operation': 'multiply', 'a': 6, 'b': 7, 'extra': 1})['ok'])

    def test_division_by_zero(self):
        self.assertFalse(self.registry.execute('calculate', {'operation': 'divide', 'a': 5, 'b': 0})['ok'])

    def test_direct_reply(self):
        client = Mock()
        client.chat_with_tools.return_value = {'role': 'assistant', 'content': 'Hello'}
        result = ToolRunner(client, self.registry).run('Hello')
        self.assertEqual((result.answer, result.trace, result.model_calls), ('Hello', [], 1))

    def test_tool_result_roundtrip(self):
        seen = []
        def respond(messages, tools):
            seen.append(deepcopy(messages))
            if len(seen) == 1:
                return call()
            return {'role': 'assistant', 'content': '42'}
        client = Mock()
        client.chat_with_tools.side_effect = respond
        result = ToolRunner(client, self.registry).run('Multiply 6 by 7')
        self.assertEqual(result.answer, '42')
        self.assertEqual(seen[1][-1]['role'], 'tool')
        self.assertEqual(seen[1][-1]['tool_name'], 'calculate')
        self.assertEqual(result.trace[0]['result']['result'], 42)

    def test_loop_limit(self):
        client = Mock()
        client.chat_with_tools.return_value = call()
        result = ToolRunner(client, self.registry, max_rounds=1).run('Calculate')
        self.assertEqual(result.status, 'tool_limit_reached')
        self.assertEqual(len(result.trace), 1)
        self.assertIsNone(result.answer)

    def test_knowledge_handler(self):
        handler = Mock(return_value={'ok': True, 'answer': '25 days', 'sources': [{'id': 2}]})
        registry = build_registry(handler)
        result = registry.execute('search_company_knowledge', {'question': 'How many vacation days?'})
        self.assertEqual(result['sources'][0]['id'], 2)
        self.assertEqual(handler.call_args.args[0].question, 'How many vacation days?')

    def test_multiple_calls(self):
        first = call()
        first['tool_calls'].extend(call(arguments={'operation': 'add', 'a': 1, 'b': 2})['tool_calls'])
        client = Mock()
        client.chat_with_tools.side_effect = [first, {'role': 'assistant', 'content': '42 and 3'}]
        result = ToolRunner(client, self.registry).run('Calculate both')
        self.assertEqual([x['result']['result'] for x in result.trace], [42, 3])


if __name__ == '__main__':
    unittest.main()
