"""Run frozen A3/A4 mechanism phases; no GPU or external Task calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2.build_suite import build,validate
from research.mechanism_suite_v2.experiment import run_phase,ARMS,CAPS,DIAG_SYSTEM,REPAIR_SYSTEM,digest
from research.verifiable_rsi_v2.meta_agent import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-followup-ablations-private/mechanism')
    p.add_argument('--phase',choices=('validate','dev','test'),default='validate');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not 1<=a.workers<=4:raise SystemExit('Workers must be 1..4')
    suite=build();audit=validate(suite);a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'suite.json').exists() and json.loads((a.output/'suite.json').read_text())!=suite:raise SystemExit('Existing suite differs')
    write_json(a.output/'suite.json',suite);write_json(a.output/'validation.json',audit)
    protocol={'suite_sha256':digest(suite),'arms':list(ARMS),'caps':CAPS,'seed':20261202,'temperature':0,'thinking':False,
        'max_tokens':3000,'automatic_retries':0,'workers':a.workers,'model':'DeepSeek-V4.1-Flash',
        'diagnosis_system':DIAG_SYSTEM,'repair_system':REPAIR_SYSTEM,'visible_rows':3,'hidden_rows':3,
        'no_task_model_generation':True,'no_final_benchmark_access':True,
        'information_whitelist':{'all':['parent_code','candidate_code','candidate_rule_ids','examples'],
            'Full':['execution_trace','model_requested_intervention_results'],
            'A3_no_intervention':['execution_trace'],'A4_no_trace':['model_requested_intervention_results']}}
    frozen=a.output/'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text())!=protocol:raise SystemExit('Frozen protocol differs')
    write_json(frozen,protocol)
    if a.phase=='validate':print(json.dumps(audit));return
    if a.phase=='test':
        if not (a.output/'dev_COMPLETED.json').exists():raise SystemExit('Complete development phase first')
        # Freeze before any heldout request. No development-dependent prompt changes this version.
        ready=a.output/'heldout_ready.json'
        receipt={'suite_sha256':digest(suite),'protocol_sha256':digest(protocol),'dev_complete_sha256':digest(json.loads((a.output/'dev_COMPLETED.json').read_text()))}
        if ready.exists() and json.loads(ready.read_text())!=receipt:raise SystemExit('Heldout freeze differs')
        write_json(ready,receipt)
    run_phase(suite,a.phase,a.output,a.workers)

if __name__=='__main__':main()
