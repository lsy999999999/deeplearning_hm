"""Receive transient credentials over stdin, start one bounded V2.2 phase."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('phase',choices=['hard_dev','hard_test','long','suite_pipeline'])
    p.add_argument('--resume-long',action='store_true',help='Resume only P2 and its report in suite_pipeline')
    a=p.parse_args()
    if a.resume_long and a.phase!='suite_pipeline':p.error('--resume-long requires suite_pipeline')
    packet=json.loads(sys.stdin.readline())
    if set(packet)!={'api_key','model','base_url'} or not all(isinstance(v,str) and v for v in packet.values()):
        raise ValueError('Credential packet schema')
    env=os.environ.copy()
    env.update(MATPOOL_API_KEY=packet['api_key'],WORKER_MODEL=packet['model'],MATPOOL_BASE_URL=packet['base_url'])
    runtime=ROOT/'.runtime'
    runtime.mkdir(exist_ok=True)
    pidfile=runtime/f'v22-{a.phase}-pid.json'
    if pidfile.exists():
        old=json.loads(pidfile.read_text())
        try:os.kill(old['pid'],0)
        except ProcessLookupError:pass
        else:
            stat=Path(f"/proc/{old['pid']}/stat")
            zombie=stat.exists() and stat.read_text().split(') ',1)[1].startswith('Z ')
            if not zombie:raise RuntimeError('Existing phase process still alive; do not duplicate')
    if a.phase=='suite_pipeline':
        command=[sys.executable,str(ROOT/'scripts/v22_hard_suite_worker.py')]
        if a.resume_long:command.append('--resume-long')
    elif a.phase=='long':
        command=[sys.executable,str(ROOT/'scripts/run_v22_long_evolution.py'),
                 '--model',str(runtime/'models/Qwen2.5-7B-Instruct')]
    else:
        command=[sys.executable,str(ROOT/'scripts/run_v22_hard_mechanism.py'),
                 '--phase','dev' if a.phase=='hard_dev' else 'test']
    logpath=runtime/f'v22-{a.phase}.log'
    with logpath.open('a') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    pidfile.write_text(json.dumps({'pid':process.pid,'phase':a.phase,'started':time.time(),'log':str(logpath)}))
    print(json.dumps({'pid':process.pid,'phase':a.phase,'log':str(logpath)}))


if __name__=='__main__':main()
