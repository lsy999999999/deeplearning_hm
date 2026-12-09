"""Read a credential once from stdin; detach a bounded worker without storing it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['connectivity', 'worker'])
    args = parser.parse_args()
    packet = json.loads(sys.stdin.readline())
    os.environ['MATPOOL_API_KEY'] = packet.pop('api_key')
    if args.action == 'connectivity':
        from research.verifiable_rsi_v2.followup_study import RecoverableClient
        out = ROOT / 'results/qwen2.5-7b-followup-preflight/server_connectivity'
        client = RecoverableClient(out, max_api_calls=1, max_tokens=64)
        try:
            result = client.request([{'role': 'system', 'content': 'Return only a JSON object.'},
                {'role': 'user', 'content': 'Return exactly {"ok":true}.'}], 'server_connectivity')
            print(json.dumps({'ok': result.get('ok') is True, 'usage': client.write_usage_summary()}))
        except Exception as exc:
            print(json.dumps({'ok': False, 'error_type': type(exc).__name__,
                              'usage': client.write_usage_summary()}))
            raise SystemExit(1)
    else:
        out = ROOT / 'results/qwen2.5-7b-followup-preflight'
        out.mkdir(parents=True, exist_ok=True)
        pidfile = out / 'worker_pid.json'
        if pidfile.exists():
            old_pid = json.loads(pidfile.read_text())['pid']
            try:
                os.kill(old_pid, 0)
                raise SystemExit('A worker already exists; refusing duplicate execution')
            except ProcessLookupError:
                pass
        with (out / 'worker.log').open('a') as log:
            child = subprocess.Popen([sys.executable, str(ROOT / 'scripts/followup_worker.py')],
                cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(json.dumps({'pid': child.pid}))
        print(json.dumps({'worker_pid': child.pid, 'log': str(out / 'worker.log')}))


if __name__ == '__main__':
    main()
