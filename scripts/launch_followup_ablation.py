"""Receive the existing API credential on stdin; detach bounded CPU mechanism study."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
packet=json.loads(sys.stdin.readline());key=packet['api_key']
out=ROOT/'results/qwen2.5-7b-followup-ablations-private';out.mkdir(parents=True,exist_ok=True)
lock=out/'worker_pid.json'
if lock.exists():
    pid=json.loads(lock.read_text())['pid']
    try:os.kill(pid,0)
    except ProcessLookupError:pass
    else:raise SystemExit('Ablation worker is already alive')
env=os.environ.copy();env['MATPOOL_API_KEY']=key
with (out/'worker.log').open('a') as log:
    child=subprocess.Popen([sys.executable,str(ROOT/'scripts/followup_ablation_worker.py')],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
lock.write_text(json.dumps({'pid':child.pid}));print(json.dumps({'worker_pid':child.pid}))
