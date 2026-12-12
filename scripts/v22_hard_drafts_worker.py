"""Queue real hard-suite draft generation after P0 releases the GPU."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    runtime=ROOT/'.runtime'
    with (runtime/'v22-hard-drafts.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('A hard draft worker already exists')
        status=runtime/'v22-hard-drafts-status.json'
        started=time.time()
        p0=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212'
        p1=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private'
        while not ((p0/'a100_cohort/EVALUATION_COMPLETED.json').exists() and (p1/'data/DATA_READY.json').exists()):
            if time.time()-started>43200:raise RuntimeError('Twelve-hour preparation wait expired')
            state=json.loads((runtime/'v22-p0-worker-status.json').read_text())
            if state['stage']=='failed':raise RuntimeError('P0 worker failed; no extra GPU work launched')
            status.write_text(json.dumps({'stage':'waiting_for_P0_and_real_data','time':time.time(),'new_api_calls':0}))
            time.sleep(30)
        subprocess.run([sys.executable,str(ROOT/'scripts/report_v22_pareto.py')],cwd=ROOT,check=True)
        status.write_text(json.dumps({'stage':'generating_real_drafts','time':time.time(),'new_api_calls':0}))
        subprocess.run([sys.executable,str(ROOT/'scripts/generate_v22_hard_drafts.py'),
                        '--model',str(runtime/'models/Qwen2.5-7B-Instruct')],cwd=ROOT,check=True)
        status.write_text(json.dumps({'stage':'drafts_ready_curation_pending','time':time.time(),'new_api_calls':0}))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT/'.runtime/v22-hard-drafts-status.json').write_text(json.dumps({'stage':'failed','error_type':type(exc).__name__,'time':time.time()}))
        raise
