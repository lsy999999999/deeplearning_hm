"""Bounded zero-API worker waits for verified weights, then validates and evaluates."""
from pathlib import Path
import fcntl
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    runtime=ROOT/'.runtime'
    with (runtime/'v22-p0-worker.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another P0 worker is active')
        status=runtime/'v22-p0-worker-status.json'
        started=time.time()
        while True:
            environment=json.loads((runtime/'v22-environment.json').read_text())
            if environment.get('status')=='weights_verified_fp16_matmul_passed':break
            if time.time()-started>21600:raise RuntimeError('Six-hour weight wait expired; no inference started')
            status.write_text(json.dumps({'stage':'waiting_for_verified_weights','time':time.time(),'new_api_calls':0}))
            print(json.dumps({'event':'waiting_for_verified_weights','elapsed_seconds':int(time.time()-started)}),flush=True)
            time.sleep(30)
        model=environment['model_path']
        for phase in ('preflight','final'):
            status.write_text(json.dumps({'stage':phase,'time':time.time(),'new_api_calls':0}))
            subprocess.run([sys.executable,str(ROOT/'scripts/run_v22_pareto_final.py'),
                            '--model',model,'--phase',phase],cwd=ROOT,check=True)
        status.write_text(json.dumps({'stage':'evaluation_complete_audit_pending','time':time.time(),'new_api_calls':0}))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT/'.runtime/v22-p0-worker-status.json').write_text(json.dumps({'stage':'failed','time':time.time(),
            'error_type':type(exc).__name__,'new_api_calls':0}))
        raise
