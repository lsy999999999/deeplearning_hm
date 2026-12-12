"""Run V2.2 P2 only after the real hard mechanism phase and P0 have completed."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.data_guard import canonical_hash,validate_pool_contract
from research.verifiable_rsi_v2.followup_study import CachedRunner,evaluate,stats
from research.verifiable_rsi_v2.schemas import TaskExample,TaskPolicy
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.v22_client import V22Client
from research.verifiable_rsi_v2.v22_long_study import run_seed
from research.verifiable_rsi_v2.v22_runner import TimedCachedRunner
from scripts.run_v22_pareto import freeze,snapshot


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--manifest',type=Path,default=ROOT/'configs/study_v2')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-long-evolution-private')
    p.add_argument('--p0',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    p.add_argument('--p1',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private')
    a=p.parse_args()
    if not (a.p0/'pareto_summary.json').exists() or not (a.p1/'test_COMPLETED.json').exists():
        raise ValueError('P0 and P1 must finish before P2; no model requests made')
    validation=json.loads((a.p1/'validation.json').read_text())
    if validation.get('passed') is not True:raise ValueError('Real hard suite acceptance required')
    working=json.loads((a.p0/'working_point.before-final.json').read_text())
    working={k:working[k] for k in ['r_max','beta','domain_drop_tolerance']}
    manifest=json.loads((a.manifest/'DATA_MANIFEST.json').read_text())
    data=json.loads((a.manifest/'tasks.json').read_text())
    if canonical_hash(data)!=manifest['tasks_sha256']:raise ValueError('Task pool payload changed')
    ledger=json.loads((a.manifest/'EXPOSURE_LEDGER.json').read_text())
    contract=validate_pool_contract(manifest['groups'],ledger['task_ids'],formal=True)
    pools={name:[TaskExample(**r) for r in rows] for name,rows in data.items() if name!='final'}
    a.output.mkdir(parents=True,exist_ok=True)
    freeze(a.output/'protocol.before-run.json',{'seeds':[43,44,45],'rounds':8,'checkpoints':[2,4,6],
        'working_point':working,'manifest_sha256':canonical_hash(manifest),'pool_contract':contract,
        'batch_size':8,'historical_final_already_opened':True,
        'scope':'New evolution, historical 600-task holdout retest; not a newly blind test'})
    # Reuse identical prompt/task/batch/model keys from the unified P0 run;
    # candidate selection only requests development IDs, never final records.
    runner=TimedCachedRunner(str(a.model),ROOT/'.runtime/v22-a100-final-cache',8,a.output/'gpu_events.jsonl')
    selections={};policies={}
    for seed in (43,44,45):
        client=V22Client(a.output/f'seed_{seed}/api',ROOT/'.runtime/v22-api-budget.json','long',37)
        selection,policy_map=run_seed(client,runner,pools,seed,a.output/f'seed_{seed}',working)
        selections[str(seed)]=selection;policies[str(seed)]=policy_map
    if len({v['pool_id_sha256'] for v in selections.values()})!=1:raise ValueError('Seeded pool contract differs')
    freeze(a.output/'selection.before-final.json',selections)
    gold=json.loads((a.manifest/'final_gold_sealed.json').read_text())
    if canonical_hash(gold)!=manifest['final_gold_sha256']:raise ValueError('Gold seal differs')
    tasks=[TaskExample(**{**r,'gold_answer':gold[r['task_id']]}) for r in data['final']]
    freeze(a.output/'final_open_receipt.json',{'selection_sha256':canonical_hash(selections),
           'final_gold_sha256':canonical_hash(gold),'historical_final_already_opened':True})
    results={};keys={}
    for seed,selection in selections.items():
        for method,pid in selection['selected'].items():
            policy=TaskPolicy(**policies[seed][pid]);key=snapshot(policy.to_dict())
            keys[(seed,method)]=key
            if key not in results:
                _,records=evaluate(runner,tasks,policy)
                results[key]=records
                write_json(a.output/'final_rollouts'/f'{key}.json',[r.to_dict() for r in records])
    tables={}
    for seed,selection in selections.items():
        base=results[keys[(seed,'B0')]]
        tables[seed]={method:{'policy_id':pid,'snapshot_sha256':keys[(seed,method)],
            **stats(results[keys[(seed,method)]],base)} for method,pid in selection['selected'].items()}
    write_json(a.output/'summary_tables.json',tables)
    write_json(a.output/'EVALUATION_COMPLETED.json',{'time':time.time(),'seeds':3,'task_rounds_per_seed':8,
        'meta_checkpoints':9,'meta_promotions':sum(s['meta_promotions'] for s in selections.values()),
        'note':'Raw experiment complete; independent rescore and agy reports still required'})


if __name__=='__main__':main()
