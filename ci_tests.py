"""Strict CI test entry point: missing dependencies must not silently skip tests."""
import sys
import unittest
from pathlib import Path


def exit_code(result: unittest.TestResult) -> int:
    return 0 if result.testsRun > 0 and result.wasSuccessful() and not result.skipped else 1


def main() -> int:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f'CI: {result.testsRun} tests, {len(result.skipped)} skipped.', flush=True)
    if result.skipped:
        print('CI rejects skipped tests: install all required dependencies.', file=sys.stderr)
    if not result.testsRun:
        print('CI rejects an empty test suite.', file=sys.stderr)
    return exit_code(result)


if __name__ == '__main__':
    raise SystemExit(main())
