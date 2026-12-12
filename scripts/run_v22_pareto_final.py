"""Recoverable A100-cohort P0 final evaluation, strictly after dev selection freeze."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.followup_study import CachedRunner, evaluate, stats, LIMITS, BASE_PROMPT
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.schemas import TaskExample, TaskPolicy
from scripts.run_v22_pareto import snapshot, freeze


def frozen_selection(output):
    raw=(output/'selection_by_rmax.before-final.json').read_bytes()
    receipt=json.loads((output/'selection_frozen_receipt.json').read_text())
    if hashlib.sha256(raw).hexdigest()!=receipt['selection_sha256']:
        raise ValueError('Selection changed after development freeze')
    points=json.loads(raw)
    policies=json.loads((output/'policies.json').read_text())
    if len(points)!=336:
        raise ValueError('All seeded settings must be frozen before final')
    lookup={snapshot(p):TaskPolicy(**p) for p in policies.values()}
    if not all(p['snapshot_sha256'] in lookup for p in points):
        raise ValueError('Missing selected policy')
    return points,lookup,receipt['selection_sha256'],snapshot(policies['43:seed_task'])


def preflight(model,manifest,output):
    import torch
    pools=json.loads((manifest/'tasks.json').read_text())
    tasks=[]
    for domain in LIMITS:
        tasks.extend(TaskExample(**r) for r in [t for t in pools['dev_task'] if t['domain']==domain][:8])
    if len(tasks)!=24:raise ValueError('24 development preflight tasks required')
    runner=CachedRunner(str(model),ROOT/'.runtime/v22-a100-preflight-cache',8)
    baseline=None
    checks={}
    for batch in (1,4,8):
        runner.raw_runner.run_batch(tasks[:1],BASE_PROMPT,'warmup',max_new_tokens=16,batch_size=1)
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        records=runner.run_batch(tasks,BASE_PROMPT,'preflight_'+str(batch),batch_size=batch)
        if baseline is None:baseline=records
        agree=sum(a.extracted_answer==b.extracted_answer for a,b in zip(baseline,records))/24
        mae=sum(abs(a.answer_span_entropy-b.answer_span_entropy) for a,b in zip(baseline,records))/24
        checks[str(batch)]={'answer_agreement':agree,'entropy_mae':mae,
                            'seconds':time.perf_counter()-started,'passed':agree==1 and mae<.005,
                            'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        write_json(output/'a100_preflight'/f'batch_{batch}.json',[r.to_dict() for r in records])
        write_json(output/'a100_preflight/batch_equivalence.json',checks)
        print(json.dumps({'event':'a100_batch_check','batch':batch,**checks[str(batch)]}),flush=True)
    accepted=all(v['passed'] for v in checks.values())
    write_json(output/'a100_preflight/acceptance.json',{'passed':accepted,'batch':8,'n':24,
               'dtype':'torch.float16','entropy_definition':'raw_last_layer_logits_v1','checks':checks,
               'scope':'Fresh A100 cohort only; not proof of exact equality with historical RTX 5090'})
    if not accepted:raise RuntimeError('Batch entropy/answer acceptance failed; final evaluation not started')


def final(model,manifest,output):
    import torch
    points,lookup,selection_sha,base_key=frozen_selection(output)
    acceptance=json.loads((output/'a100_preflight/acceptance.json').read_text())
    if acceptance.get('passed') is not True or acceptance['batch']!=8:
        raise ValueError('Fresh hardware preflight required')
    cohort=output/'a100_cohort'
    cohort.mkdir(exist_ok=True)
    config={'selection_sha256':selection_sha,'batch':8,'model_path':str(model),
            'model_revision':'a09a35458c702b33eeacc393d103063234e8bc28',
            'torch':torch.__version__,'transformers':importlib.metadata.version('transformers'),
            'gpu':torch.cuda.get_device_name(),'dtype':'float16','limits':LIMITS,
            'entropy_definition':'raw_last_layer_logits_v1','new_api_calls':0,
            'historical_results_reused':False,
            'reason':'Separate complete hardware cohort avoids mixing old RTX5090 and new A100 rollouts'}
    freeze(cohort/'run_config.before-final.json',config)
    data=json.loads((manifest/'tasks.json').read_text())
    contract=json.loads((manifest/'DATA_MANIFEST.json').read_text())
    gold=json.loads((manifest/'final_gold_sealed.json').read_text())
    if canonical_hash(gold)!=contract['final_gold_sha256']:raise ValueError('Final gold hash differs')
    tasks=[TaskExample(**{**r,'gold_answer':gold[r['task_id']]}) for r in data['final']]
    if len(tasks)!=600 or Counter(t.domain for t in tasks)!=Counter(hotpotqa=200,twowiki=200,gsm8k=200):
        raise ValueError('Unexpected final pool')
    freeze(cohort/'final_open_receipt.json',{'selection_sha256':selection_sha,'final_gold_sha256':canonical_hash(gold),
           'historical_final_already_opened':True})
    runner=CachedRunner(str(model),ROOT/'.runtime/v22-a100-final-cache',8)
    results={}
    keys=[base_key]+sorted({p['snapshot_sha256'] for p in points}-{base_key})
    for index,key in enumerate(keys):
        policy=lookup[key]
        path=cohort/'final_rollouts'/f'{key}.json'
        # evaluate() reuses every completed batch but re-runs the complete original
        # batch after a partial cache miss, preserving the frozen padding shape.
        print(json.dumps({'event':'final_snapshot','index':index+1,'total':len(keys),
                          'policy':policy.policy_id,'snapshot':key}),flush=True)
        raw,records=evaluate(runner,tasks,policy)
        write_json(path,[r.to_dict() for r in records])
        results[key]=records
        write_json(cohort/'progress.json',{'completed_snapshots':index+1,'total_snapshots':len(keys),
                   'completed_snapshot_keys':list(results),'time':time.time()})
    baseline=results[base_key]
    all_stats={key:stats(rs,baseline) for key,rs in results.items()}
    mapped=[{**p,'final_metrics':all_stats[p['snapshot_sha256']]} for p in points]
    write_json(cohort/'pareto_points.json',mapped)
    write_json(cohort/'snapshot_summary.json',all_stats)
    if hashlib.sha256((output/'selection_by_rmax.before-final.json').read_bytes()).hexdigest()!=selection_sha:
        raise ValueError('Selection changed during final evaluation')
    write_json(cohort/'EVALUATION_COMPLETED.json',{'time':time.time(),'snapshots':len(results),'tasks_per_snapshot':600,
               'selection_points':len(mapped),'selection_sha256':selection_sha,'new_api_calls':0,
               'note':'Raw evaluation complete; independent audit, plots and agy report still required'})
    print('A100 P0 evaluation complete; audit/report pending.',flush=True)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--phase',choices=['preflight','final'],required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=ROOT/'configs/study_v2')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    a=p.parse_args()
    frozen_selection(a.output)
    (preflight if a.phase=='preflight' else final)(a.model,a.manifest,a.output)


if __name__=='__main__':main()
