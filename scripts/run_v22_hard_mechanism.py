"""Start actual hard-suite calls only after full real-data hardness acceptance."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2_hard.validate_hard_suite import validate
from research.mechanism_suite_v2_hard.experiment import run_phase,DIAGNOSIS,REPAIR
from research.verifiable_rsi_v2.meta_agent import write_json
from scripts.run_v22_pareto import freeze


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--phase',choices=['validate','dev','test'],required=True)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private')
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    suite_path=a.root/'suite.json'
    suite=json.loads(suite_path.read_text())
    exclusions=json.loads((a.root/'data/final_exclusions.json').read_text())
    if a.phase=='validate':
        result=validate(suite,a.root,set(exclusions['task_ids']),set(exclusions['question_sha256']))
        result['suite_sha256']=hashlib.sha256(suite_path.read_bytes()).hexdigest()
        write_json(a.root/'validation.json',result)
        print(json.dumps({'passed':True,'units':result['units']}));return
    validation=json.loads((a.root/'validation.json').read_text())
    if validation.get('passed') is not True or validation['suite_sha256']!=hashlib.sha256(suite_path.read_bytes()).hexdigest():
        raise ValueError('Validated real hard suite required; no API request sent')
    if a.phase=='test' and not (a.root/'dev_COMPLETED.json').exists():raise ValueError('Development phase must finish first')
    freeze(a.root/'protocol.before-run.json',{'suite_sha256':validation['suite_sha256'],
        'diagnosis_prompt':DIAGNOSIS,'repair_prompt':REPAIR,'arms':['Full','A3_no_intervention','A4_no_trace'],
        'temperature':.2,'seed_requested':False,'repeat_note':'Three independent stochastic requests; provider seed not requested',
        'model':os.environ.get('WORKER_MODEL','DeepSeek-V4-Flash'),'base_url':os.environ.get('MATPOOL_BASE_URL','https://token.matpool.com/v1'),
        'caps':{'dev':96,'test':432},'opportunities_per_unit_arm_repeat':2,'source_unchanged_after_model':True})
    run_phase(suite,a.phase,a.root)


if __name__=='__main__':main()
