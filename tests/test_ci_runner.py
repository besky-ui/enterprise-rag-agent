import unittest
from ci_tests import exit_code


class CITestPolicy(unittest.TestCase):
    def test_success(self):
        result = unittest.TestResult()
        result.testsRun = 1
        self.assertEqual(exit_code(result), 0)

    def test_empty(self):
        self.assertEqual(exit_code(unittest.TestResult()), 1)

    def test_skips(self):
        result = unittest.TestResult()
        result.testsRun = 1
        result.skipped.append(('example', 'missing dependency'))
        self.assertEqual(exit_code(result), 1)

    def test_failure_or_error(self):
        for field in ('failures', 'errors', 'unexpectedSuccesses'):
            with self.subTest(field=field):
                result = unittest.TestResult()
                result.testsRun = 1
                getattr(result, field).append('example')
                self.assertEqual(exit_code(result), 1)
