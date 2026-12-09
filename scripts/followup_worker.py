"""GPU worker with service restoration on success/failure and bounded phase subprocesses."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/qwen2.5-7b-followup-preflight'
MODEL = '/data/models/Qwen2.5-7B-Instruct'


def state(phase, **extra):
    value = {'phase': phase, 'time': time.time(), **extra}
    path = OUT / 'worker_state.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)
    print(json.dumps(value), flush=True)


def command(args, phase):
    state(phase)
    subprocess.run(args, cwd=ROOT, env=os.environ.copy(), check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    active = subprocess.run(['systemctl', 'is-active', 'vllm.service'],
                            capture_output=True, text=True).stdout.strip() == 'active'
    state('starting', original_vllm_active=active)
    stopped = False
    try:
        command([sys.executable, '-m', 'pytest', 'tests/test_verifiable_rsi_v2.py',
                 'tests/test_followup_main.py', '-q'], 'tests')
        if not (ROOT / 'configs/study_v2/DATA_MANIFEST.json').exists():
            raise RuntimeError('Formal data is not frozen')
        if active:
            command(['sudo', '-n', 'systemctl', 'stop', 'vllm.service'], 'stopping_vllm')
            stopped = True
        common = [sys.executable, '-m', 'research.verifiable_rsi_v2.followup_study', '--model', MODEL]
        batch_out = 'results/qwen2.5-7b-followup-preflight/batch_check'
        if not (ROOT / batch_out / 'selected_batch.json').exists():
            command(common + ['--phase', 'batch-check', '--manifest-dir',
                'results/verifiable-rsi-v2-smoke/smoke_frozen_36', '--output', batch_out], 'batch_check')
        bs = json.loads((ROOT / batch_out / 'selected_batch.json').read_text())['batch_size']
        if not (OUT / 'smoke/smoke_report.json').exists():
            command(common + ['--phase', 'smoke', '--manifest-dir',
                'results/verifiable-rsi-v2-smoke/smoke_frozen_36', '--output',
                'results/qwen2.5-7b-followup-preflight/smoke', '--batch-size', str(bs)], 'smoke')
        command(common + ['--phase', 'main', '--batch-size', str(bs)], 'formal_main')
        state('complete', selected_batch=bs)
    except Exception as exc:
        state('failed', error_type=type(exc).__name__)
        # Parent errors here contain only command strings with no credential arguments.
        traceback.print_exc()
        raise
    finally:
        if stopped:
            result = subprocess.run(['sudo', '-n', 'systemctl', 'start', 'vllm.service'],
                                    timeout=180, capture_output=True, text=True)
            restored = subprocess.run(['systemctl', 'is-active', 'vllm.service'],
                                     capture_output=True, text=True).stdout.strip()
            (OUT / 'service_restore.json').write_text(json.dumps({
                'original_active': active, 'restart_returncode': result.returncode,
                'restored_state': restored, 'time': time.time()}, indent=2))
            print('VLLM_RESTORED', restored, flush=True)


if __name__ == '__main__':
    main()
