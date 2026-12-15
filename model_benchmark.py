"""Reproducible local model comparison using the existing synthetic evaluations.

Run only with the API and other inference clients stopped. Reports are local.
The benchmark unloads only its selected models and the project's embedding model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from uuid import uuid4

import requests

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:11434'
EMBEDDING = 'qwen3-embedding:0.6b'
DEFAULT_MODELS = ('qwen2.5:7b', 'qwen3:4b-instruct', 'llama3.1:8b')
SUITES = (
    ('dense', 'rag_evaluation.py', ['--retrieval', 'dense'], 14),
    ('hybrid', 'rag_evaluation.py', ['--retrieval', 'hybrid'], 14),
    ('tools', 'tool_evaluation.py', [], 10),
    ('supervisor', 'supervisor_evaluation.py', [], 9),
)
PROMPT = ('Explain in four concise sentences what retrieval-augmented generation is, '
          'why retrieval is useful, and one limitation. Answer in English.')


def summarize_log(log: str, expected: int, returncode: int) -> dict:
    # Only inspect the final summary, never text generated in an answer.
    if '\n--- SUMMARY ---' in log:
        summary = log.rsplit('\n--- SUMMARY ---', 1)[1]
    elif '\nRegression pass rate:' in log:
        # Supervisor prints no SUMMARY heading; require a single exact summary line.
        summary = '\nRegression pass rate:' + log.rsplit('\nRegression pass rate:', 1)[1]
    else:
        summary = ''
    matches = re.findall(r'^Regression pass rate:\s*(\d+)/(\d+)\s*$', summary, re.M)
    if len(matches) != 1 or returncode not in (0, 1):
        return {'complete': False, 'returncode': returncode, 'passed': None, 'total': expected, 'median_s': None}
    passed, total = map(int, matches[0])
    if total != expected or not 0 <= passed <= total or (returncode == 0) != (passed == total):
        return {'complete': False, 'returncode': returncode, 'passed': None, 'total': expected, 'median_s': None}
    match = re.search(r'^Median (?:end-to-end )?latency:\s*([0-9]+(?:\.[0-9]+)?)\s*s', summary, re.M)
    return {'complete': True, 'returncode': returncode, 'passed': passed, 'total': total,
            'median_s': float(match[1]) if match else None}


def probe_metrics(data: dict, wall_s: float) -> dict:
    def seconds(key):
        val = data.get(key)
        return val / 1e9 if isinstance(val, (int, float)) and val >= 0 else None
    count = data.get('eval_count')
    duration = seconds('eval_duration')
    return {'wall_s': wall_s, 'load_s': seconds('load_duration'),
            'server_s': seconds('total_duration'), 'prompt_tokens': data.get('prompt_eval_count'),
            'output_tokens': count, 'generation_s': duration,
            'tokens_per_s': count / duration if type(count) is int and count >= 0 and duration else None,
            'done_reason': data.get('done_reason')}


def gpu_snapshot() -> list[dict] | None:
    try:
        p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
        rows = []
        for line in p.stdout.splitlines():
            name, used, total = line.rsplit(',', 2)
            rows.append({'name': name.strip(), 'used_mib': int(used.strip()), 'total_mib': int(total.strip())})
        return rows or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Ollama:
    def __init__(self):
        self.session = requests.Session()
        self.session.trust_env = False

    def close(self):
        self.session.close()

    def call(self, method, path, **kwargs):
        response = self.session.request(method, BASE + path, timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()

    def running(self):
        return self.call('GET', '/api/ps')['models']

    def snapshot(self):
        return {'ollama': [{k: m.get(k) for k in ('name', 'digest', 'size', 'size_vram', 'context_length')}
                           for m in self.running()], 'gpu': gpu_snapshot()}

    def unload(self, allowed):
        running = self.running()
        unexpected = {m['name'] for m in running} - set(allowed)
        if unexpected:
            raise RuntimeError('Other models are loaded; stop them yourself first: ' + ', '.join(sorted(unexpected)))
        for item in running:
            self.call('POST', '/api/generate', json={'model': item['name'], 'keep_alive': 0, 'stream': False})
        deadline = time.monotonic() + 15
        while self.running():
            if time.monotonic() >= deadline:
                raise RuntimeError('Models did not unload; stop other Ollama clients and retry.')
            time.sleep(.2)

    def probe(self, model, context):
        start = time.perf_counter()
        data = self.call('POST', '/api/chat', json={'model': model, 'messages': [{'role': 'user', 'content': PROMPT}],
                        'stream': False, 'keep_alive': '10m', 'options': {'num_ctx': context, 'temperature': 0,
                        'seed': 42, 'num_predict': 128}})
        if data.get('done') is not True:
            raise RuntimeError('Incomplete Ollama probe.')
        return probe_metrics(data, time.perf_counter() - start)


def run_suite(model, context, suite, folder, timeout):
    name, filename, flags, expected = suite
    command = [sys.executable, '-u', str(ROOT / filename), '--model', model, '--context', str(context), *flags]
    log_path = folder / (name + '.log')
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    print(f'  {name}: running {expected} cases...', flush=True)
    start = time.perf_counter()
    try:
        with log_path.open('wb') as output:
            p = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=env, timeout=timeout)
        result = summarize_log(log_path.read_text(encoding='utf-8', errors='replace'), expected, p.returncode)
    except subprocess.TimeoutExpired:
        result = {'complete': False, 'returncode': None, 'passed': None, 'total': expected, 'median_s': None, 'error': 'timeout'}
    result.update(wall_s=round(time.perf_counter()-start, 3), log=str(log_path.name))
    print(f"  {name}: {result['passed']}/{expected}" if result['complete'] else f'  {name}: INCOMPLETE (see log)', flush=True)
    return result


def aggregate(suites):
    if set(suites) != {s[0] for s in SUITES} or not all(s['complete'] for s in suites.values()):
        return None
    return sum(s['passed'] for s in suites.values())


def median_available(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else None


def write_report(folder, report):
    (folder / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    parser.add_argument('--context', type=int, default=4096, choices=(2048, 4096, 8192))
    parser.add_argument('--warm-runs', type=int, default=3, choices=range(1, 11))
    parser.add_argument('--suite-timeout', type=int, default=900)
    parser.add_argument('--output', type=Path, default=Path.home()/'.enterprise-rag-agent'/'benchmarks')
    args = parser.parse_args()
    if args.suite_timeout <= 0 or len(set(args.models)) != len(args.models) or EMBEDDING in args.models:
        parser.error('Use unique generation models and a positive timeout.')
    client = Ollama()
    folder = args.output / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    folder.mkdir(parents=True)
    report = {'context': args.context, 'embedding': EMBEDDING, 'models': [], 'warm_runs': args.warm_runs,
              'notes': 'Synthetic regression tests; model defaults used by existing evaluators. VRAM snapshots, not peak. Warm repeated prompt may use cache.'}
    allowed = set(args.models) | {EMBEDDING}
    try:
        report['ollama_version'] = client.call('GET', '/api/version').get('version')
        tags = {m['name']: m for m in client.call('GET', '/api/tags')['models']}
        missing = allowed - tags.keys()
        if missing:
            raise RuntimeError('Install missing models first: ' + ', '.join(sorted(missing)))
        for index, model in enumerate(args.models, 1):
            print(f'\n--- {model} ---', flush=True)
            client.unload(allowed)
            sub = folder / f'model-{index}'
            sub.mkdir()
            entry = {'model': model, 'tag_metadata': {k: tags[model].get(k) for k in ('digest','size','details')},
                     'baseline': client.snapshot(), 'suites': {}, 'log_directory': sub.name}
            report['models'].append(entry)
            try:
                entry['cold'] = client.probe(model, args.context)
                entry['warm'] = [client.probe(model, args.context) for _ in range(args.warm_runs)]
                entry['warm_median_tokens_per_s'] = median_available(entry['warm'], 'tokens_per_s')
                entry['warm_median_wall_s'] = median_available(entry['warm'], 'wall_s')
                entry['generation_snapshot'] = client.snapshot()
                for suite in SUITES:
                    result = run_suite(model, args.context, suite, sub, args.suite_timeout)
                    entry['suites'][suite[0]] = result
                    result['snapshot'] = client.snapshot()
                    write_report(folder, report)
                entry['total_passed'] = aggregate(entry['suites'])
            except (requests.RequestException, RuntimeError, OSError, ValueError, KeyError) as exc:
                entry['error'] = f'{type(exc).__name__}: {exc}'
                entry['total_passed'] = None
                print(f'  Model run incomplete: {entry["error"]}', flush=True)
            finally:
                write_report(folder, report)
        client.unload(allowed)
    finally:
        client.close()
        write_report(folder, report)
    print('\n--- MODEL COMPARISON ---')
    for row in report['models']:
        score = row.get('total_passed')
        scores = ' | '.join(f'{name}: {result["passed"]}/{result["total"]}' for name,result in row['suites'].items())
        print(f"{row['model']}: {score if score is not None else 'INCOMPLETE'}/47 | {scores}")
        print(f"  cold wall s: {row.get('cold',{}).get('wall_s')} | warm tok/s: {row.get('warm_median_tokens_per_s')}")
        for label, snap in [('generation',row.get('generation_snapshot',{})), ('after hybrid',row['suites'].get('hybrid',{}).get('snapshot',{}))]:
            print(f"  {label}: {[(m['name'], round(m['size_vram']/2**20,1) if m.get('size_vram') is not None else None) for m in snap.get('ollama',[])]} MiB | GPU {snap.get('gpu')}")
    print(f'Report: {folder / "summary.json"}')
    return int(any(row.get('total_passed') is None for row in report['models']))


if __name__ == '__main__':
    raise SystemExit(main())
