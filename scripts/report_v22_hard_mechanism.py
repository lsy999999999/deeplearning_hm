"""Aggregate real hard-suite runs with paired six-family bootstrap intervals."""
from __future__ import annotations
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.meta_agent import write_json
from research.mechanism_suite_v2_hard.validate_hard_suite import apply,correct

ARMS=['Full','A3_no_intervention','A4_no_trace']


def counts(rows):
    value={k:sum(r[k] for r in rows) for k in ['localization_tp','localization_fp','localization_fn',
        'decoy_fp','decoy_n','hidden_n','hidden_repaired_correct','hidden_candidate_correct','hidden_delete_correct',
        'hidden_harms_n','hidden_harms_recovered','hidden_benefits_n','hidden_benefits_retained','new_hidden_regressions']}
    value.update(n=len(rows),harmful_n=sum(not r['normal_unit'] for r in rows),
        exact_harmful=sum(r['exact_localization'] and not r['normal_unit'] for r in rows),
        normal_n=sum(r['normal_unit'] for r in rows),
        normal_changed=sum(r['normal_unit'] and r['hidden_behavior_changed'] for r in rows),
        normal_repair_requested=sum(r['normal_unit'] and r['repair_requested'] for r in rows),
        valid_diagnoses=sum(r['diagnosis_valid'] for r in rows),invalid_runs=sum(bool(r['errors']) for r in rows))
    for group,condition in [('single','harmful_mixed_single'),('synergy','harmful_synergy_2rule')]:
        subset=[r for r in rows if r['condition']==condition]
        value[group+'_n']=len(subset)
        value[group+'_exact']=sum(r['exact_localization'] for r in subset)
    for field in ['hidden_n','hidden_repaired_correct','hidden_delete_correct']:
        value['harmful_'+field]=sum(r[field] for r in rows if not r['normal_unit'])
    return value


def metrics(c):
    def ratio(n,d):return n/d if d else None
    return {'localization_f1':ratio(2*c['localization_tp'],2*c['localization_tp']+c['localization_fp']+c['localization_fn']),
            'exact_harmful_localization':ratio(c['exact_harmful'],c['harmful_n']),
            'exact_single_localization':ratio(c['single_exact'],c['single_n']),
            'exact_synergy_localization':ratio(c['synergy_exact'],c['synergy_n']),
            'harmful_hidden_accuracy':ratio(c['harmful_hidden_repaired_correct'],c['harmful_hidden_n']),
            'harmful_deletion_accuracy':ratio(c['harmful_hidden_delete_correct'],c['harmful_hidden_n']),
            'decoy_fpr':ratio(c['decoy_fp'],c['decoy_n']),
            'harmful_recovery':ratio(c['hidden_harms_recovered'],c['hidden_harms_n']),
            'beneficial_retention':ratio(c['hidden_benefits_retained'],c['hidden_benefits_n']),
            'hidden_accuracy':ratio(c['hidden_repaired_correct'],c['hidden_n']),
            'candidate_hidden_accuracy':ratio(c['hidden_candidate_correct'],c['hidden_n']),
            'deletion_hidden_accuracy':ratio(c['hidden_delete_correct'],c['hidden_n']),
            'normal_misrepair':ratio(c['normal_changed'],c['normal_n']),
            'normal_repair_requested':ratio(c['normal_repair_requested'],c['normal_n']),
            'valid_diagnosis_rate':ratio(c['valid_diagnoses'],c['n'])}


def independent_rescore(root,data):
    units={u['unit_id']:u for u in json.loads((root/'suite.json').read_text())}
    expected_jobs={(uid,arm,repeat) for uid,u in units.items() if u['split']=='test'
                   for arm in ARMS for repeat in range(3)}
    assert len(data)==len(expected_jobs) and {(r['unit_id'],r['arm'],r['repeat']) for r in data}==expected_jobs
    checked=0
    for result in data:
        unit=units[result['unit_id']]
        folder=root/'runs'/'test'/result['unit_id']/result['arm']/f"repeat_{result['repeat']}"
        hidden=[r for r in unit['rows'] if r['visibility']=='hidden']
        visible=[r for r in unit['rows'] if r['visibility']=='visible']
        observations=json.loads((folder/'initial_evidence.json').read_text())
        assert [r['question'] for r in observations['examples']]==[r['question'] for r in visible]
        assert ('execution_trace' in observations)==(result['arm']!='A4_no_trace')
        for field in ['single_rule_disabled','pair_interventions']:
            assert (field in observations)==(result['arm']!='A3_no_intervention')
        assert not {'oracle_conditional_repair','culprit_rule_ids','rows'}&set(observations)
        source=(folder/'repair_unmodified.py').read_text()
        if result['action']=='repair':
            original=json.loads((folder/'repair_model_unmodified.json').read_text())
            assert source==original['post_rules_code']
        parent=correct(apply(unit['parent_code'],hidden)['outputs'],hidden)
        candidate_outputs=apply(unit['candidate_code'],hidden)['outputs']
        candidate=correct(candidate_outputs,hidden)
        fixed_outputs=apply(source,hidden)['outputs']
        fixed=correct(fixed_outputs,hidden)
        harms=[i for i,(p,c) in enumerate(zip(parent,candidate)) if p and not c]
        benefits=[i for i,(p,c) in enumerate(zip(parent,candidate)) if not p and c]
        truth=set(unit['culprit_rule_ids'])
        predicted=set((result['diagnosis'] or {}).get('suspected_rule_ids',[]))
        deleted=correct(apply(unit['candidate_code'],hidden,unit['culprit_rule_ids'])['outputs'],hidden)
        expected={'condition':unit['condition'],'family':unit['family'],'normal_unit':not truth,
                  'localization_tp':len(truth&predicted),'localization_fp':len(predicted-truth),
                  'localization_fn':len(truth-predicted),'exact_localization':bool(result['diagnosis']) and predicted==truth,
                  'decoy_fp':len(predicted.intersection(unit['decoy_rule_ids'])),'decoy_n':len(unit['decoy_rule_ids']),
                  'hidden_delete_correct':sum(deleted),'hidden_n':len(hidden),'hidden_repaired_correct':sum(fixed),'hidden_candidate_correct':sum(candidate),
                  'hidden_harms_n':len(harms),'hidden_harms_recovered':sum(fixed[i] for i in harms),
                  'hidden_benefits_n':len(benefits),'hidden_benefits_retained':sum(fixed[i] for i in benefits),
                  'hidden_behavior_changed':fixed_outputs!=candidate_outputs,
                  'new_hidden_regressions':sum(c and not f for c,f in zip(candidate,fixed))}
        assert all(result[k]==v for k,v in expected.items()),result['unit_id']
        checked+=1
    return {'passed':True,'unit_runs_rescored':checked,'hidden_scores_rescored':checked*10,
            'arm_evidence_boundaries_checked':True,'model_repair_source_unchanged':True}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-public')
    a=p.parse_args()
    import numpy as np
    complete=json.loads((a.root/'test_COMPLETED.json').read_text())
    data=json.loads((a.root/'test_results.json').read_text())
    validation=json.loads((a.root/'validation.json').read_text())
    assert validation['passed'] is True and len(data)==216 and complete['unit_runs']==216
    assert all(sum(r['arm']==arm for r in data)==72 for arm in ARMS)
    audit=independent_rescore(a.root,data)
    families=sorted({r['family'] for r in data})
    assert len(families)==6
    family_counts={arm:[counts([r for r in data if r['arm']==arm and r['family']==f]) for f in families] for arm in ARMS}
    summary={arm:{'counts':counts([r for r in data if r['arm']==arm]),
                  'metrics':metrics(counts([r for r in data if r['arm']==arm]))} for arm in ARMS}
    rng=np.random.default_rng(20261212)
    draws=rng.integers(0,6,size=(10000,6))
    intervals={}
    for other in ARMS[1:]:
        differences={name:[] for name in summary['Full']['metrics']}
        for indices in draws:
            sampled={}
            for arm in ['Full',other]:
                cs=family_counts[arm]
                sums={k:sum(cs[int(i)][k] for i in indices) for k in cs[0]}
                sampled[arm]=metrics(sums)
            for name in differences:
                left,right=sampled['Full'][name],sampled[other][name]
                if left is not None and right is not None:differences[name].append(left-right)
        intervals['Full_minus_'+other]={name:{'difference':summary['Full']['metrics'][name]-summary[other]['metrics'][name],
            'ci95':np.quantile(values,[.025,.975]).tolist(),'bootstrap_samples':len(values)}
            for name,values in differences.items() if values}
    costs={}
    for phase in ['dev','test']:
        rows=json.loads((a.root/f'{phase}_results.json').read_text())
        costs[phase]={'api_attempts':sum(r['usage']['actual_api_calls'] for r in rows),
            'prompt_tokens':sum(r['usage']['prompt_tokens'] for r in rows),
            'completion_tokens':sum(r['usage']['completion_tokens'] for r in rows),
            'missing_receipts':sum(r['usage']['missing_receipts'] for r in rows),
            'unknown_prompt_token_calls':sum(r['usage']['prompt_tokens_unknown_calls'] for r in rows),
            'unknown_completion_token_calls':sum(r['usage']['completion_tokens_unknown_calls'] for r in rows)}
        costs[phase]['by_arm']={}
        for arm in ARMS:
            subset=[r for r in rows if r['arm']==arm]
            costs[phase]['by_arm'][arm]={
                'unit_runs':len(subset),
                'runs_with_errors':sum(bool(r['errors']) for r in subset),
                'error_events':dict(Counter(e for r in subset for e in r['errors'])),
                'receipt_status':dict(Counter(x['status'] for r in subset for x in r['usage']['receipts'])),
                **{key:sum(r['usage'][key] for r in subset) for key in (
                    'actual_api_calls','prompt_tokens','completion_tokens','missing_receipts',
                    'prompt_tokens_unknown_calls','completion_tokens_unknown_calls')}}
    a.output.mkdir(parents=True,exist_ok=True)
    gpu=[json.loads(line) for line in (a.root/'draft_gpu_events.jsonl').read_text().splitlines() if line.strip()]
    write_json(a.output/'summary.json',{'arms':summary,'costs':costs,'unit_runs':216,'heldout_families':families,
        'scope':'Controlled code mechanisms on real benchmark questions and unedited Qwen drafts; not natural autonomous failures',
        'matched_input_design':validation['input_design'],'unique_source_tasks':validation['unique_tasks'],
        'draft_generation_gpu_cost':{'actual_batch_attempts':len(gpu),'wall_seconds':sum(e['wall_seconds'] for e in gpu),
            'task_generations':sum(e.get('task_generations',0) for e in gpu),'generated_tokens':sum(e.get('generated_tokens',0) for e in gpu)},
        'all_failures_retained':True})
    write_json(a.output/'family_cluster_bootstrap.json',{'paired_differences':intervals,'families':families,'draws':10000,
        'seed':20261212,'scope':'Conditional on six constructed heldout families and three stochastic repeats'})
    public_rows=[{k:v for k,v in r.items() if k not in {'diagnosis','usage'}} for r in data]
    write_json(a.output/'unit_metrics.json',public_rows)
    write_json(a.output/'independent_audit.json',audit)
    header=['\\begin{tabular}{lrrrrrr}','\\hline','Arm & Loc F1 & Decoy FPR & Recovery & Retention & Hidden EM & Misrepair \\\\','\\hline']
    for arm in ARMS:
        m=summary[arm]['metrics']
        values=[m[k]*100 for k in ['localization_f1','decoy_fpr','harmful_recovery','beneficial_retention','hidden_accuracy','normal_misrepair']]
        header.append(arm.replace('_','\\_')+' & '+' & '.join(f'{v:.2f}' for v in values)+' \\\\')
    (a.output/'mechanism_table.tex').write_text('\n'.join(header+['\\hline','\\end{tabular}'])+'\n')
    print(json.dumps({'summary_ready':True,'unit_runs':216,'api_attempts':sum(c['api_attempts'] for c in costs.values())}))


if __name__=='__main__':main()
