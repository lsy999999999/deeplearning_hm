"""After immutable dev selection, audit existing final results without inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_v22_pareto import snapshot
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.scoring import score_prediction


def audit(source,output):
    path=output/'selection_by_rmax.before-final.json'
    raw=path.read_bytes()
    receipt=json.loads((output/'selection_frozen_receipt.json').read_text())
    if hashlib.sha256(raw).hexdigest()!=receipt['selection_sha256']:
        raise ValueError('Selection was changed after freeze')
    selected=json.loads(raw)
    policies=json.loads((output/'policies.json').read_text())
    snapshots={snapshot(p):p for p in policies.values()}
    baseline=snapshot(policies['43:seed_task'])
    needed={r['snapshot_sha256'] for r in selected}|{baseline}
    records={}
    coverage=[]
    for key in sorted(needed):
        p=source/'final_rollouts'/f'{key}.json'
        if not p.exists():
            coverage.append({'snapshot_sha256':key,'status':'missing_600_task_evaluation',
                             'policy_id':snapshots[key]['policy_id']})
            continue
        rows=json.loads(p.read_text())
        assert len(rows)==600 and len({r['task_id'] for r in rows})==600
        assert Counter(r['domain'] for r in rows)==Counter(hotpotqa=200,twowiki=200,gsm8k=200)
        for r in rows:
            assert r['metadata']['entropy_definition']=='raw_last_layer_logits_v1'
            assert r['model_id']=='Qwen2.5-7B-Instruct'
            assert r['metadata']['post_rules_sha256']==hashlib.sha256(snapshots[key]['post_rules_code'].encode()).hexdigest()
            em,f1,_=score_prediction(r['domain'],r['metadata']['post_rules_output'],r['gold_answer'])
            assert abs(em-r['em'])<1e-10 and abs(f1-r['f1'])<1e-10
        records[key]=rows
        coverage.append({'snapshot_sha256':key,'status':'existing_600_results_validated',
                         'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    base={r['task_id']:r for r in records[baseline]}
    stats={}
    for key,rs in records.items():
        assert {r['task_id'] for r in rs}==set(base)
        domains={d:sum(r['em'] for r in rs if r['domain']==d)/200 for d in ('hotpotqa','twowiki','gsm8k')}
        stats[key]={'macro_em':sum(domains.values())/3,'worst_domain_em':min(domains.values()),
                    'domain_em':domains,
                    'regressions':sum(base[r['task_id']]['em']>=.5 and r['em']<.5 for r in rs),
                    'improvements':sum(base[r['task_id']]['em']<.5 and r['em']>=.5 for r in rs)}
    points=[{**r,'final_metrics':stats.get(r['snapshot_sha256'])} for r in selected]
    missing=[r for r in coverage if r['status'].startswith('missing')]
    report={'selection_sha256':receipt['selection_sha256'],'coverage':coverage,
            'existing_snapshots':len(records),'missing_snapshots':len(missing),
            'selection_points':len(points),'points_with_final':sum(p['final_metrics'] is not None for p in points),
            'historical_final_already_opened':True,'new_api_calls':0,'new_gpu_calls':0,
            'stage':'final_mapping_incomplete' if missing else 'final_mapping_complete',
            'note':'No final aggregate across seeds is reported when any selected seed lacks results'}
    write_json(output/'final_coverage_audit.json',report)
    write_json(output/'pareto_points.partial.json',points)
    return report


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'results/qwen2.5-7b-followup-main')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    a=p.parse_args()
    r=audit(a.source,a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='coverage'},ensure_ascii=False))


if __name__=='__main__':
    main()
