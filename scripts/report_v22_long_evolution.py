"""Rescore P2 final records and export seeded means, costs and source evolution."""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.scoring import score_prediction
from scripts.run_v22_pareto import snapshot


def checkpoint_gpu_cost(root, gpu):
    """Attribute actual cache misses in the sequential checkpoint windows."""
    evidence=root/'checkpoint_windows.json'
    if not evidence.exists():
        ledger=json.loads((ROOT/'.runtime/v22-api-budget.json').read_text())
        starts={r['purpose']:r['reserved_unix'] for r in ledger['attempts'] if r['phase']=='long'}
        windows=[]
        for seed in (43,44,45):
            for step in (2,4,6):
                marker=root/f'seed_{seed}/self/meta_after_{step}/checkpoint_complete.json'
                name=f's{seed}_checkpoint_{step}'
                assert json.loads(marker.read_text())['result']['checkpoint']==name
                windows.append([name,starts[name+'_meta_self'],marker.stat().st_mtime])
        write_json(evidence,windows)
    windows=json.loads(evidence.read_text())
    assert len(windows)==9
    breakdown={}
    last_end=0
    for name,start,end in windows:
        assert last_end<=start<=end
        last_end=end
        events=[e for e in gpu if start<=e['time']<end]
        breakdown[name]={'actual_batch_attempts':len(events),
            'wall_seconds':sum(e['wall_seconds'] for e in events),
            'task_generations':sum(e.get('task_generations',0) for e in events),
            'generated_tokens':sum(e.get('generated_tokens',0) for e in events)}
    totals={k:sum(row[k] for row in breakdown.values()) for k in next(iter(breakdown.values()))}
    return {**totals,'per_checkpoint':breakdown,
            'scope':'Batch wall time on cache misses from Meta request reservation through checkpoint completion, including parent probes. Excludes API latency and cache hits.'}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-long-evolution-private')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-long-evolution-public')
    a=p.parse_args();root=a.root
    complete=json.loads((root/'EVALUATION_COMPLETED.json').read_text())
    selections=json.loads((root/'selection.before-final.json').read_text())
    receipt=json.loads((root/'final_open_receipt.json').read_text())
    assert canonical_hash(selections)==receipt['selection_sha256']
    final=json.loads((ROOT/'configs/study_v2/tasks.json').read_text())['final']
    gold=json.loads((ROOT/'configs/study_v2/final_gold_sealed.json').read_text())
    assert canonical_hash(gold)==receipt['final_gold_sha256']
    assert set(gold)=={t['task_id'] for t in final}
    assert len(gold)==600
    tables=json.loads((root/'summary_tables.json').read_text())
    assert set(selections)==set(tables)=={'43','44','45'}
    assert len({s['pool_id_sha256'] for s in selections.values()})==1
    assert all(s['task_rounds_per_branch']==8 and len(s['meta_checkpoints'])==3 for s in selections.values())
    methods=['B0','B1','B2','B3(bounded)','M(fixed)','M(self)']
    saved={};baseline={};hashes={}
    for seed,selection in selections.items():
        policies=json.loads((root/f'seed_{seed}/policies.json').read_text())
        assert set(selection['selected'])==set(methods)
        assert len(selection['meta_checkpoints'])==3
        for method,pid in selection['selected'].items():
            key=snapshot(policies[pid]);hashes[(seed,method)]=key
            if key not in saved:
                path=root/'final_rollouts'/f'{key}.json'
                records=json.loads(path.read_text())
                assert len(records)==600 and len({r['task_id'] for r in records})==600
                for r in records:
                    assert r['gold_answer']==gold[r['task_id']]
                    em,f1,_=score_prediction(r['domain'],r['metadata']['post_rules_output'],r['gold_answer'])
                    assert abs(em-r['em'])<1e-10 and abs(f1-r['f1'])<1e-10
                saved[key]=records
        baseline[seed]={r['task_id']:r for r in saved[hashes[(seed,'B0')]]}
    metrics={}
    for seed in selections:
        metrics[seed]={}
        for method in methods:
            rs=saved[hashes[(seed,method)]];base=baseline[seed]
            assert {r['task_id'] for r in rs}==set(base)
            domain_em={d:statistics.mean(r['em'] for r in rs if r['domain']==d) for d in ['hotpotqa','twowiki','gsm8k']}
            domain_f1={d:statistics.mean(r['f1'] for r in rs if r['domain']==d) for d in domain_em}
            metrics[seed][method]={'policy_id':selections[seed]['selected'][method],
                'domain_em':domain_em,'domain_f1':domain_f1,'macro_em':statistics.mean(domain_em.values()),
                'macro_f1':statistics.mean(domain_f1.values()),'worst_domain_em':min(domain_em.values()),
                'regressions':sum(base[r['task_id']]['em']>=.5 and r['em']<.5 for r in rs),
                'improvements':sum(base[r['task_id']]['em']<.5 and r['em']>=.5 for r in rs),
                'nonincreasing_entropy_regressions':sum(base[r['task_id']]['em']>=.5 and r['em']<.5 and
                    r['answer_span_entropy']<=base[r['task_id']]['answer_span_entropy'] for r in rs)}
            assert abs(metrics[seed][method]['macro_em']-tables[seed][method]['mean_em'])<1e-10
    summary={}
    for method in methods:
        rows=[metrics[seed][method] for seed in selections]
        summary[method]={}
        for field in ['macro_em','macro_f1','worst_domain_em','regressions','improvements','nonincreasing_entropy_regressions']:
            values=[r[field] for r in rows]
            summary[method][field]={'mean':statistics.mean(values),'sd':statistics.stdev(values)}
        for field in ['domain_em','domain_f1']:
            summary[method][field]={d:{'mean':statistics.mean(r[field][d] for r in rows),
                'sd':statistics.stdev(r[field][d] for r in rows)} for d in rows[0][field]}
    receipts=[]
    for seed in selections:receipts.extend(json.loads((root/f'seed_{seed}/api/usage_receipt.json').read_text())['receipts'])
    meta=[r for r in receipts if '_meta_self' in r['purpose'] or '_shadow_' in r['purpose']]
    gpu=[json.loads(line) for line in (root/'gpu_events.jsonl').read_text().splitlines() if line.strip()]
    def cost(rows):
        return {'api_attempts_with_receipts':len(rows),'prompt_tokens':sum(r.get('prompt_tokens') or 0 for r in rows),
            'completion_tokens':sum(r.get('completion_tokens') or 0 for r in rows),
            'prompt_unknown_calls':sum(r.get('prompt_tokens') is None for r in rows),
            'completion_unknown_calls':sum(r.get('completion_tokens') is None for r in rows)}
    delta={seed:{k:metrics[seed]['M(self)'][k]-metrics[seed]['M(fixed)'][k]
                for k in ['macro_em','worst_domain_em','regressions','improvements']} for seed in selections}
    a.output.mkdir(parents=True,exist_ok=True)
    decisions={}
    for seed in selections:
        entries=json.loads((root/f'seed_{seed}/candidates_pool.json').read_text())
        decisions[seed]=[{'purpose':e['purpose'],'status':e['status'],'error_type':e.get('error_type'),
            'reasons':e.get('report',{}).get('bounded_risk',{}).get('reasons',[]),
            **{k:e.get('report',{}).get('aggregation',{}).get(k) for k in ['improvements','regressions']}}
            for e in entries]
    write_json(a.output/'task_decisions.json',decisions)
    write_json(a.output/'summary.json',{'methods':summary,'per_seed':metrics,'self_minus_fixed':delta,
        'meta_promotions':complete['meta_promotions'],'meta_checkpoints':9,'total_cost':cost(receipts),'meta_extra_cost':cost(meta),
        'meta_extra_gpu_cost':checkpoint_gpu_cost(root,gpu),
        'actual_meta_self_requests':sum('_meta_self' in r['purpose'] for r in receipts),
        'valid_shadow_pairs':sum(c.get('valid_shadow_pair',False) for s in selections.values() for c in s['meta_checkpoints']),
        'incremental_task_gpu_cost':{'actual_batch_attempts':len(gpu),'wall_seconds':sum(e['wall_seconds'] for e in gpu),
            'task_generations':sum(e.get('task_generations',0) for e in gpu),'generated_tokens':sum(e.get('generated_tokens',0) for e in gpu),
            'scope':'Only actual cache misses; reused P0 records are not charged as new GPU work'},
        'scope':'Eight-round real evolution with frozen bounded risk; historical final holdout retest, not a newly blind test'})
    write_json(a.output/'independent_audit.json',{'passed':True,'unique_snapshots_rescored':len(saved),
        'rows_rescored':600*len(saved),'seed_count':3,'methods':methods,'meta_checkpoints':9,
        'pool_id_sha256_identical':len({s['pool_id_sha256'] for s in selections.values()})==1})
    trajectories=[]
    for seed in selections:
        old=(ROOT/'research/verifiable_rsi_v2/seed_meta_policy.py').read_text()
        for checkpoint in (2,4,6):
            directory=root/f'seed_{seed}/self/meta_after_{checkpoint}'
            result=json.loads((directory/'meta_self_update.json').read_text())
            path=directory/'meta_candidate.py'
            candidate=path.read_text() if path.exists() else None
            row={'seed':seed,'checkpoint':checkpoint,'promoted':result['promoted'],
                 'candidate_sha256':hashlib.sha256(candidate.encode()).hexdigest() if candidate else None,
                 'old_sha256':hashlib.sha256(old.encode()).hexdigest(),'error_type':result.get('error_type'),
                 'valid_shadow_pair':result.get('valid_shadow_pair',False),
                 'shadow_status':{k:{'status':v['status'],'error_type':v.get('error_type')}
                                  for k,v in result.get('branches',{}).items()},
                 'risk_objective_new_minus_old':result.get('risk_objective_new_minus_old') if result.get('valid_shadow_pair') else None}
            if candidate:
                # Publish generic strategy source, omitting source with any frozen question embedded.
                all_questions=[]
                manifest=ROOT/'configs/study_v2/tasks.json'
                if manifest.exists():all_questions=[r['question'] for rs in json.loads(manifest.read_text()).values() for r in rs]
                private=any(q and q in candidate for q in all_questions)
                row['source_public']=not private
                if not private:
                    target=a.output/'meta_sources'/f's{seed}_after_{checkpoint}.py'
                    target.parent.mkdir(exist_ok=True)
                    target.write_text(candidate)
                    (target.with_suffix('.diff')).write_text(''.join(difflib.unified_diff(old.splitlines(True),candidate.splitlines(True),fromfile='parent_meta',tofile='candidate_meta')))
            trajectories.append(row)
            if result['promoted']:old=candidate
    write_json(a.output/'meta_trajectory.json',trajectories)
    evolution=[]
    for seed in selections:
        directory=root/f'seed_{seed}'
        baseline_rows=json.loads((directory/'baseline_dev.json').read_text())
        for branch in ['fixed','self']:
            evolution.append({'seed':int(seed),'branch':branch,'round':0,'policy_id':'seed_task',
                              'dev_em':statistics.mean(r['em'] for r in baseline_rows)})
            for round_id in range(1,9):
                folder='shared' if round_id<=2 else branch
                state=json.loads((directory/folder/f'round_{round_id}/round_complete.json').read_text())
                evolution.append({'seed':int(seed),'branch':branch,'round':round_id,
                    'policy_id':state['policy']['policy_id'],'dev_em':statistics.mean(r['em'] for r in state['dev'])})
    write_json(a.output/'evolution_trajectory.json',evolution)
    table=['\\begin{tabular}{lrrrr}','\\hline','Method & Macro EM & Worst EM & Regressions & Improvements \\\\','\\hline']
    for method in methods:
        values=[]
        for key in ['macro_em','worst_domain_em','regressions','improvements']:
            factor=100 if key.endswith('em') else 1
            values.append(f"${factor*summary[method][key]['mean']:.2f} \\pm {factor*summary[method][key]['sd']:.2f}$")
        table.append(method.replace('_','\\_')+' & '+' & '.join(values)+' \\\\')
    (a.output/'long_evolution_table.tex').write_text('\n'.join(table+['\\hline','\\end{tabular}'])+'\n')
    print(json.dumps({'summary_ready':True,'meta_promotions':complete['meta_promotions'],'checkpoints':9}))


if __name__=='__main__':main()
