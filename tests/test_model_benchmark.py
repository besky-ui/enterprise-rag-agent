import unittest
from unittest.mock import patch, Mock
from model_benchmark import aggregate, median_available, probe_metrics, summarize_log, Ollama, gpu_snapshot, SUITES


class BenchmarkTests(unittest.TestCase):
    def test_regression_failure_is_valid_measurement(self):
        result = summarize_log('header\n--- SUMMARY ---\nRegression pass rate: 9/14\nMedian end-to-end latency: 0.303 s\n', 14, 1)
        self.assertEqual((result['complete'], result['passed'], result['median_s']), (True, 9, .303))

    def test_successful_supervisor(self):
        self.assertTrue(summarize_log('header\nRegression pass rate: 9/9\nMedian latency: 0.672 s\n', 9, 0)['complete'])

    def test_incomplete_or_inconsistent(self):
        for log, rc in [('traceback',1), ('\nRegression pass rate: 8/9\n',0), ('\nRegression pass rate: 8/8\n',0), ('\nRegression pass rate: 9/9\n',2)]:
            self.assertFalse(summarize_log(log, 9, rc)['complete'])

    def test_metrics_nanoseconds(self):
        metrics = probe_metrics({'eval_count': 60,'eval_duration':2_000_000_000,'load_duration':500_000_000}, 3)
        self.assertEqual(metrics['tokens_per_s'],30)
        self.assertEqual(metrics['load_s'],.5)
        self.assertIsNone(probe_metrics({'eval_count':60,'eval_duration':0},1)['tokens_per_s'])

    def test_aggregate_requires_all_suites(self):
        rows = {name:{'complete':True,'passed':n} for name,_,_,n in SUITES}
        self.assertEqual(aggregate(rows),47)
        rows['tools']['complete']=False
        self.assertIsNone(aggregate(rows))
        self.assertIsNone(aggregate({}))

    def test_median_missing_metrics(self):
        self.assertEqual(median_available([{'x':1},{'x':None},{'x':3}], 'x'),2)
        self.assertIsNone(median_available([{}],'x'))

    def test_unrelated_model_not_unloaded(self):
        c=Ollama()
        try:
            with patch.object(c,'running',return_value=[{'name':'unrelated:latest'}]), patch.object(c,'call') as call:
                with self.assertRaises(RuntimeError): c.unload({'allowed:latest'})
                call.assert_not_called()
        finally: c.close()

    def test_gpu_optional(self):
        with patch('model_benchmark.subprocess.run', side_effect=FileNotFoundError):
            self.assertIsNone(gpu_snapshot())
        with patch('model_benchmark.subprocess.run', return_value=Mock(stdout='NVIDIA GeForce RTX 3070, 1000, 8192\n')):
            self.assertEqual(gpu_snapshot()[0]['used_mib'],1000)

if __name__ == '__main__': unittest.main()
