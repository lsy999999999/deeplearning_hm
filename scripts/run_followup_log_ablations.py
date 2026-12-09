"""A1/A2/A5/A6 on frozen natural candidates. Never read final gold or call models."""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.aggregators import aggregate_candidate, parent_weighted_dual_gate, dual_signal_gate
from research.verifiable_rsi_v2.schemas import PairedTaskDelta
from research.verifiable_rsi_v2.meta_agent import write_json


def read(p):return json.loads(p.read_text())
def mean(xs):return statistics.mean(xs) if xs else None

def select_gate(ds,method,k,epsilon=.05):
    if method=='v1':return [x.delta for x in dual_signal_gate(ds,k)]
    return [x.delta for x in parent_weighted_dual_gate(ds,k,mode=method,epsilon=epsilon)]

def metrics(ds,selected):
    total=sum(d.outcome_bucket=='regressed' for d in ds)
    caught=sum(d.outcome_bucket=='regressed' for d in selected)
    negatives=len(ds)-total
    return {'selected':len(selected),'caught':caught,'total_regressions':total,
        'recall':caught/total if total else None,
        'regression_precision':caught/len(selected) if selected else None,
        'candidate_error_precision':sum(d.cand_em<.5 for d in selected)/len(selected) if selected else None,
        'false_positives':len(selected)-caught,'fpr':(len(selected)-caught)/negatives if negatives else None}

def random_metrics(ds,k,seed):
    rng=random.Random(seed)
    trials=[metrics(ds,rng.sample(ds,min(k,len(ds)))) for _ in range(200)]
    return {key:mean([v[key] for v in trials]) if trials[0][key] is not None else None for key in trials[0]}|{
        'recall_sd':statistics.stdev([v['recall'] for v in trials]) if trials[0]['recall'] is not None else None,
        'trials':200,'seed':seed}

def acceptance(report,remove_gate=False):
    agg=report['aggregation']; cf=report['counterfactual']
    # inspect_candidate overwrote blocked with OR(any regression). Reconstruct the
    # original independent veto from saved domain changes + actual LOO evidence.
    veto=any(x<0 for x in cf['domain_em_changes'].values()) or any(e['implicated_rules'] for e in cf['evidence'])
    return not veto and (remove_gate or agg['regressions']==0) and agg['improvements']>agg['regressions']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=ROOT/'results/qwen2.5-7b-followup-main')
    ap.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-followup-ablations-public/log_replay');a=ap.parse_args()
    if not (a.source/'COMPLETED.json').exists():raise SystemExit('Completed frozen main study required')
    a.output.mkdir(parents=True,exist_ok=True)
    allowed={f.name for f in fields(PairedTaskDelta)}
    a1=[];a2=[];a6=[];audit=[];unique=set();frozen={}
    invalid=0
    for seed in (43,44,45):
        folder=a.source/f'seed_{seed}';pool=read(folder/'candidates_pool.json');options=[]
        for entry in pool:
            if not entry.get('report') or not entry.get('rollouts'):
                invalid+=1;continue
            if entry['parent_id']!='seed_task':raise ValueError('Actual parent changed; load actual parent paired log explicitly')
            p=folder/f"relative_seed_{entry['policy_id']}.json";frozen[str(p.relative_to(a.source))]=hashlib.sha256(p.read_bytes()).hexdigest()
            ds=[PairedTaskDelta(**{k:v for k,v in row.items() if k in allowed}) for row in read(p)]
            if len(ds)!=120 or len({d.task_id for d in ds})!=120:raise ValueError('Unexpected dev pairs')
            source_hash=hashlib.sha256(json.dumps({k:entry['policy'][k] for k in ('system_prompt','post_rules_code')},sort_keys=True).encode()).hexdigest()
            is_unique=source_hash not in unique;unique.add(source_hash)
            safe=acceptance(entry['report'])
            options.append((entry,ds,safe))
            a6.append({'seed':seed,'policy_id':entry['policy_id'],'source_sha256':source_hash,
                'unique_source_first':is_unique,'default_accept':safe,
                'A_gate_off_accept':acceptance(entry['report'],True),
                'score_only_accept':entry['report']['aggregation']['improvements']>entry['report']['aggregation']['regressions'],
                'regressions':entry['report']['aggregation']['regressions'],
                'improvements':entry['report']['aggregation']['improvements']})
            for eps in (.01,.05,.1):
                for k in (5,10,12,15,20,30):
                    random_at_k=random_metrics(ds,k,20261202+seed*1000+k)
                    for method in ('dual','spike_only','confident_disagreement_only','v1'):
                        t=time.perf_counter();selected=select_gate(ds,method,k,eps);seconds=time.perf_counter()-t
                        m=metrics(ds,selected); matched=random_metrics(ds,len(selected),20261202+seed*1000+k)
                        a2.append({'seed':seed,'policy_id':entry['policy_id'],'source_sha256':source_hash,
                            'unique_source_first':is_unique,'epsilon':eps,'budget_k':k,'method':method,
                            **m,'selection_seconds':seconds,'random_at_k':random_at_k,'random_matched_m':matched})
            # Independent label permutation check on selected IDs.
            shuffled=[PairedTaskDelta(**(d.__dict__|{'parent_em':0.,'cand_em':1.})) for d in ds]
            assert [d.task_id for d in select_gate(ds,'dual',12)]==[d.task_id for d in select_gate(shuffled,'dual',12)]
            audit.append({'seed':seed,'policy_id':entry['policy_id'],'label_invariance':True})
        for alpha in (.15,.25,.35):
            for lam in (.5,1.,2.):
                reports=[(e,aggregate_candidate(e['policy_id'],ds,alpha,lam),safe) for e,ds,safe in options]
                for method,key in [('MeanScore','b1_mean_score'),('MeanEntropy','b2_neg_mean_entropy'),
                    ('CVaR','b3_neg_cvar_delta_h'),('WorstDomain','b3_neg_worst_domain_delta_h'),('MeanStd','b3_neg_mean_std_h')]:
                    eligible=[(e,r) for e,r,safe in reports if safe]
                    # Full safety requires positive net gain. If no candidate survives, parent remains.
                    picked=max(eligible,key=lambda x:(getattr(x[1],key),x[0]['policy_id']))[0] if eligible else None
                    a1.append({'seed':seed,'alpha':alpha,'lambda':lam,'method':method,
                        'eligible_candidates':len(eligible),'selected_policy_id':picked['policy_id'] if picked else 'seed_task',
                        'evaluation':'development selection only; no new post-final heldout claims'})
    grouped=[]
    for eps in (.01,.05,.1):
        for k in (5,10,12,15,20,30):
            for method in ('dual','spike_only','confident_disagreement_only','v1'):
                rows=[r for r in a2 if r['epsilon']==eps and r['budget_k']==k and r['method']==method]
                positives=sum(r['total_regressions'] for r in rows);caught=sum(r['caught'] for r in rows)
                grouped.append({'epsilon':eps,'budget_k':k,'method':method,'candidate_exposures':len(rows),
                    'regression_exposures':positives,'micro_recall':caught/positives if positives else None,
                    'macro_recall':mean([r['recall'] for r in rows if r['recall'] is not None]),
                    'mean_selected':mean([r['selected'] for r in rows]),
                    'random_k_micro_recall':sum(r['random_at_k']['caught'] for r in rows)/positives if positives else None,
                    'random_matched_m_micro_recall':sum(r['random_matched_m']['caught'] for r in rows)/positives if positives else None})
    a5=[]
    for seed in (43,44,45):
        s=read(a.source/f'seed_{seed}/meta_checkpoint/meta_self_update.json')
        a5.append({'seed':seed,'checkpoint':s,'final':{k:v for k,v in read(a.source/'summary_tables.json')[str(seed)].items() if k in ('M(fixed)','M(self)')}})
    receipts=read(a.source/'usage_receipt.json')['receipts']
    meta_receipts=[r for r in receipts if '_meta_' in r['purpose']]
    write_json(a.output/'A1_aggregation.json',a1);write_json(a.output/'A2_gate_candidates.json',a2)
    write_json(a.output/'A2_gate_summary.json',grouped);write_json(a.output/'A5_meta.json',{'seeds':a5,'meta_checkpoint_receipts':meta_receipts})
    write_json(a.output/'A6_acceptance.json',a6)
    write_json(a.output/'A5_cost_summary.json',{'checkpoint_api_calls':len(meta_receipts),
        'input_tokens':sum(r.get('prompt_tokens') or 0 for r in meta_receipts),
        'output_tokens':sum(r.get('completion_tokens') or 0 for r in meta_receipts),
        'scope':'Self proposal + old/new shadow API; additional Task GPU cost is not allocated by these receipts'})
    summary={'candidate_attempts':len(a6)+invalid,'evaluated_candidates':len(a6),'invalid_or_unevaluated':invalid,
        'unique_policy_sources':len(unique),'A1_all_strict_rules_retain_seed':all(r['selected_policy_id']=='seed_task' for r in a1),
        'A6_default_accepted':sum(r['default_accept'] for r in a6),
        'A6_gate_off_accepted':sum(r['A_gate_off_accept'] for r in a6),
        'A6_extra_bad_accepted':sum(r['A_gate_off_accept'] and not r['default_accept'] and r['regressions']>0 for r in a6),
        'score_only_bad_accepted':sum(r['score_only_accept'] and r['regressions']>0 for r in a6),
        'new_model_calls':0,'no_final_gold_read':True,'post_main_analysis':True,
        'dedup_scope':'A2 primary counts all candidate opportunities; repeated policies are dependent, not independent trials',
        'A6_veto_reconstruction':'Recomputed saved original domain/LOO veto before inspect_candidate OR regression wrapper'}
    write_json(a.output/'SUMMARY.json',summary);write_json(a.output/'input_hashes.json',frozen)
    write_json(a.output/'validation.json',{'passed':all(r['label_invariance'] for r in audit),'label_invariance':audit})
    row=next(r for r in grouped if r['epsilon']==.05 and r['budget_k']==12 and r['method']=='dual')
    text=['# 同日志消融：A1/A2/A5/A6','',
        '这是主实验完成后的离线分析。A1敏感性只报告开发选择，不新增final选优或宣称事前注册。A2只评估风险检出效率；标签只用于评分。', '',
        f"有效候选机会{len(a6)}，无效/未评估{invalid}，去重策略源码{len(unique)}。候选机会并非独立实验，跨种子/重复补丁存在依赖。",'',
        f"A1：所有相同严格安全门槛的排序规则均保留原始策略：{summary['A1_all_strict_rules_retain_seed']}。本轮不能声称某风险聚合器胜出。",'',
        f"A2：ε=.05、k=12，完整V2退步micro recall={row['micro_recall']:.4f}；同最大预算随机={row['random_k_micro_recall']:.4f}；按实际检查数匹配随机={row['random_matched_m_micro_recall']:.4f}。完整曲线与200次随机均值/波动见JSON。",'',
        'A5：3次Meta自改均未晋级，真实固定/自改分支最终相同。没有观察到递归收益；具体额外调用tokens见A5_meta.json。','',
        f"A6：默认通过{summary['A6_default_accepted']}，仅去逐题门槛通过{summary['A6_gate_off_accepted']}，额外坏候选{summary['A6_extra_bad_accepted']}。保留域/因果否决；不得把删除全部否决的score-only基线（放行{summary['score_only_bad_accepted']}个有退步候选）当作单因素A6。",'',
        '无退步候选的召回为null；FPR分母是所有非退步题，candidate_error_precision与regression_precision分别报告。没有新模型调用。']
    (a.output/'REPORT_CN.md').write_text('\n'.join(text)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
