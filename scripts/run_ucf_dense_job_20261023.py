#!/usr/bin/env python3
"""Durable dense UCF inference -> prediction replay -> scoring -> result audit.

The inference phase gates all test forwards on exact twelve-model validation
witness replay. No retry, training, CPU substitution or notification is created.
Final numeric reproduction must pass before the job can be marked complete.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
PHASES = ('inference', 'prediction_audit', 'scoring', 'results_audit')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exclusive(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def update(path, value):
    temporary = path.with_suffix('.tmp')
    exclusive(temporary, value)
    temporary.replace(path)


def commands(manifest, output):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    common = ['--execution-manifest', str(manifest)]
    predictions = str(output / 'inference/prediction_registry.json')
    return {
        'inference': [str(PYTHON), str(ROOT / 'scripts/evaluate_ucf_dense_20261023.py'),
                      *common, '--output-directory', str(output / 'inference')],
        'prediction_audit': [str(PYTHON), str(ROOT / 'scripts/audit_ucf_dense_predictions_20261023.py'),
                             *common, '--prediction-registry', predictions,
                             '--output-directory', str(output / 'prediction_audit')],
        'scoring': [str(PYTHON), str(ROOT / 'scripts/score_ucf_dense_20261023.py'), *common,
                    '--prediction-registry', predictions,
                    '--prediction-audit', str(output / 'prediction_audit/report.json'),
                    '--output-directory', str(output / 'results')],
        'results_audit': [str(PYTHON), str(ROOT / 'scripts/audit_ucf_dense_results_20261023.py'), *common,
                          '--prediction-registry', predictions,
                          '--prediction-audit', str(output / 'prediction_audit/report.json'),
                          '--results-directory', str(output / 'results'),
                          '--output-directory', str(output / 'results_audit')],
    }


def check_admission(manifest, readiness):
    sys.path.insert(0, str(ROOT))
    from vad.ucf_dense_execution_20261023 import read_dense_execution
    read_dense_execution(manifest)
    audit = read(readiness)
    if (audit.get('purpose') != 'independent_ucf_dense_execution_readiness'
            or audit.get('passed') is not True
            or audit.get('execution_manifest_sha256') != sha(manifest)
            or not audit.get('pinned_files_sha256')):
        raise ValueError('Independent readiness review of this exact dense execution is required.')
    for path, digest in audit['pinned_files_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Readiness source or test evidence changed: ' + path)


def check_results_completion(output, manifest):
    report_path = Path(output) / 'results_audit/report.json'
    report = read(report_path)
    if (report.get('schema') != 'ucf_dense_results_audit_v1'
            or report.get('purpose') != 'independent_ucf_dense_final_results_reproduction'
            or report.get('status') != 'completed' or report.get('passed') is not True
            or report.get('execution_manifest_sha256') != sha(manifest)
            or report.get('results_sha256') != sha(Path(output) / 'results/results.json')
            or not report.get('artifact_sha256')):
        raise ValueError('Complete independent final numeric reproduction is required.')
    for path, expected in report['artifact_sha256'].items():
        if sha(path) != expected:
            raise ValueError('A final result audit dependency changed: ' + path)
    return {'path': str(report_path), 'sha256': sha(report_path)}


def run_job(manifest, readiness, output):
    manifest, readiness, output = (Path(p).resolve() for p in (manifest, readiness, output))
    check_admission(manifest, readiness)
    output.mkdir(parents=True, exist_ok=False)
    cmds = commands(manifest, output)
    lock = {'purpose': 'ucf_dense_fixed12_job', 'created_utc': now(), 'commands': cmds,
            'execution_manifest': str(manifest), 'execution_manifest_sha256': sha(manifest),
            'readiness_audit': str(readiness), 'readiness_sha256': sha(readiness),
            'supervisor_sha256': sha(__file__), 'python_sha256': sha(PYTHON),
            'retries_allowed': False, 'training_allowed': False, 'CPU_fallback_allowed': False}
    exclusive(output / 'launch_lock.json', lock)
    state = {'purpose': 'ucf_dense_fixed12_job_status', 'status': 'running', 'started_utc': now(),
             'pid': os.getpid(), 'current_phase': None, 'completed_phases': [], 'phase_results': {},
             'execution_manifest': str(manifest), 'execution_manifest_sha256': sha(manifest),
             'training_performed': False, 'dense_test_metrics_computed': False,
             'final_results_independently_reproduced': False, 'retries_allowed': False}
    update(output / 'job.json', state)
    current = None

    def stop(signum, _frame):
        if current is not None and current.poll() is None:
            current.send_signal(signum)
        raise KeyboardInterrupt('Dense test supervisor interrupted; no automatic retry.')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    try:
        for phase in PHASES:
            check_admission(manifest, readiness)
            for path, expected in [(manifest, lock['execution_manifest_sha256']),
                                   (readiness, lock['readiness_sha256']),
                                   (Path(__file__), lock['supervisor_sha256']), (PYTHON, lock['python_sha256'])]:
                if sha(path) != expected:
                    raise ValueError('A frozen launch identity changed: ' + str(path))
            state.update(current_phase=phase, phase_started_utc=now())
            update(output / 'job.json', state)
            started = time.monotonic()
            with (output / (phase + '.stdout.log')).open('xb') as stdout, \
                 (output / (phase + '.stderr.log')).open('xb') as stderr:
                current = subprocess.Popen(cmds[phase], cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                state['child_pid'] = current.pid
                update(output / 'job.json', state)
                code = current.wait()
            state['phase_results'][phase] = {'exit_code': code, 'completed_utc': now(),
                                              'elapsed_seconds': time.monotonic() - started}
            if code != 0:
                raise RuntimeError(f'{phase} failed with exit code {code}; subsequent phases were not started.')
            state['completed_phases'].append(phase)
            if phase == 'scoring':
                state['dense_test_metrics_computed'] = True
            if phase == 'results_audit':
                state['independent_results_audit'] = check_results_completion(output, manifest)
                state['final_results_independently_reproduced'] = True
            update(output / 'job.json', state)
        state.update(status='completed_and_independently_numerically_reproduced',
                     completed_utc=now(), current_phase=None, child_pid=None)
        update(output / 'job.json', state)
    except BaseException as error:
        if current is not None and current.poll() is None:
            current.terminate()
            try:
                current.wait(timeout=20)
            except subprocess.TimeoutExpired:
                current.kill()
                current.wait(timeout=20)
        state.update(status='failed', failed_utc=now(), error=repr(error), child_pid=None)
        update(output / 'job.json', state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution-manifest', type=Path, required=True)
    parser.add_argument('--readiness-audit', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    run_job(args.execution_manifest, args.readiness_audit, args.output_directory)
