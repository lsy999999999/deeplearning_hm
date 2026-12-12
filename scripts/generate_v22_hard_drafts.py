"""Generate unedited Qwen drafts for pinned real public nonfinal questions."""
from __future__ import annotations
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.followup_study import CachedRunner,BASE_PROMPT,LIMITS
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.schemas import TaskExample


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private')
    a=p.parse_args()
    data=json.loads((a.root/'data/tasks.json').read_text())
    ready=json.loads((a.root/'data/DATA_READY.json').read_text())
    if canonical_hash(data)!=ready['task_pool_sha256']:raise ValueError('Real source pool changed')
    excludes=json.loads((a.root/'data/final_exclusions.json').read_text())
    if set(excludes['task_ids'])&{r['task_id'] for r in data}:raise ValueError('Historical final overlap')
    runner=CachedRunner(str(a.model),ROOT/'.runtime/v22-hard-draft-cache',8)
    manifest=[]
    for domain in LIMITS:
        tasks=sorted([TaskExample(**r) for r in data if r['domain']==domain],key=lambda t:t.task_id)
        for offset in range(0,len(tasks),8):
            chunk=tasks[offset:offset+8]
            records=runner.run_batch(chunk,BASE_PROMPT,'hard_source_baseline')
            for task,record in zip(chunk,records):
                rid=hashlib.sha256(task.task_id.encode()).hexdigest()
                path=Path('drafts/baseline')/(rid+'.json')
                record=replace(record,metadata={**record.metadata,'question_sha256':hashlib.sha256(task.question.encode()).hexdigest(),
                    'context_sha256':hashlib.sha256(task.context.encode()).hexdigest(),
                    'source_task_sha256':canonical_hash(task.to_dict()),'prompt_sha256':hashlib.sha256(BASE_PROMPT.encode()).hexdigest()})
                write_json(a.root/path,record.to_dict())
                manifest.append({'task_id':task.task_id,'receipt':str(path),
                    'draft_sha256':hashlib.sha256(record.raw_output.encode()).hexdigest(),
                    'source':task.metadata['provenance'],'model':'Qwen/Qwen2.5-7B-Instruct','dtype':'float16'})
            write_json(a.root/'DRAFT_PROGRESS.json',{'domain':domain,'domain_completed':offset+len(chunk),
                       'domain_total':len(tasks),'completed':len(manifest),'total':len(data),'time':time.time()})
    write_json(a.root/'draft_manifest.json',manifest)
    write_json(a.root/'DRAFTS_READY.json',{'rows':len(manifest),'time':time.time(),'new_api_calls':0,
               'draft_manifest_sha256':canonical_hash(manifest),'source_pool_sha256':ready['task_pool_sha256'],
               'note':'All raw outputs are actual model generations; no manual draft rewrites'})


if __name__=='__main__':main()
