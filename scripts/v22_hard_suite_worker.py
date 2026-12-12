"""Wait for real drafts, construct/validate suite, then run P1 and P2 in order."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    os.umask(0o077)
    runtime=ROOT/'.runtime'
    with (runtime/'v22-suite-pipeline.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Suite pipeline already exists')
        status=runtime/'v22-suite-pipeline-status.json'
        private=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private'
        started=time.time()
        while not (private/'DRAFTS_READY.json').exists():
            if time.time()-started>86400:raise RuntimeError('24-hour real-draft wait expired')
            progress=runtime/'v22-hard-drafts-status.json'
            if progress.exists() and json.loads(progress.read_text())['stage']=='failed':
                raise RuntimeError('Real-draft generation failed; no mechanism requests launched')
            status.write_text(json.dumps({'stage':'waiting_for_real_drafts','time':time.time()}))
            time.sleep(30)
        phases=[('construct',['scripts/build_v22_hard_suite.py']),
                ('hard_dev',['scripts/run_v22_hard_mechanism.py','--phase','dev']),
                ('hard_test',['scripts/run_v22_hard_mechanism.py','--phase','test']),
                ('hard_report',['scripts/report_v22_hard_mechanism.py']),
                ('natural',['scripts/run_v22_natural_cases.py']),
                ('long',['scripts/run_v22_long_evolution.py','--model',str(runtime/'models/Qwen2.5-7B-Instruct')]),
                ('long_report',['scripts/report_v22_long_evolution.py'])]
        if sys.argv[1:]==['--resume-long']:
            if not (private/'natural/COMPLETED.json').exists():
                raise RuntimeError('Natural cases incomplete')
            phases=phases[-2:]
        for name,arguments in phases:
            status.write_text(json.dumps({'stage':name,'time':time.time()}))
            subprocess.run([sys.executable,*[str(ROOT/arguments[0]),*arguments[1:]]],cwd=ROOT,check=True)
        status.write_text(json.dumps({'stage':'raw_experiments_done_reports_pending','time':time.time()}))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT/'.runtime/v22-suite-pipeline-status.json').write_text(json.dumps({'stage':'failed','error_type':type(exc).__name__,'time':time.time()}))
        raise
