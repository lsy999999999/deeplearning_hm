"""Read-only check of original frozen implementation and currently running service."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
main=ROOT/'results/qwen2.5-7b-followup-main'
freeze=json.loads((main/'pre_run_source_freeze.json').read_text())
mismatches=[name for name,h in freeze.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h]
assert not mismatches,mismatches
state=subprocess.check_output(['systemctl','is-active','vllm.service'],text=True).strip()
with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=10) as response:health=response.status
paths=['research/mechanism_suite_v2/build_suite.py','research/mechanism_suite_v2/experiment.py',
 'scripts/run_followup_log_ablations.py','scripts/run_followup_mechanism_ablation.py',
 'scripts/report_followup_ablations.py','scripts/launch_followup_ablation.py','scripts/followup_ablation_worker.py',
 'tests/test_followup_ablations.py']
value={'checked_unix':time.time(),'main_frozen_source_files':len(freeze),'main_source_mismatches':mismatches,
 'vllm_state':state,'vllm_health_http':health,'observed_source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
 'source_snapshot_scope':'Post-execution observed source; this receipt is not a retrospective pre-run freeze'}
p=ROOT/'results/qwen2.5-7b-followup-ablations-public/runtime_audit.json';p.write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps({'main_source_mismatches':mismatches,'vllm_state':state,'health_http':health}))
