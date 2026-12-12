"""Independently rescore all frozen A100 snapshots before publishing Pareto tables."""
from __future__ import annotations

import argparse
from collections import defaultdict,Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.scoring import score_prediction
from research.verifiable_rsi_v2.meta_agent import write_json


def audit_and_report(output):
    raw=(output/'selection_by_rmax.before-final.json').read_bytes()
    receipt=json.loads((output/'selection_frozen_receipt.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==receipt['selection_sha256']
    selected=json.loads(raw)
    cohort=output/'a100_cohort'
    complete=json.loads((cohort/'EVALUATION_COMPLETED.json').read_text())
    assert complete['selection_sha256']==receipt['selection_sha256']
    base_key=next(r['snapshot_sha256'] for r in selected if r['policy_id']=='seed_task')
    records={}
    files={}
    for key in {r['snapshot_sha256'] for r in selected}:
        p=cohort/'final_rollouts'/f'{key}.json'
        rows=json.loads(p.read_text())
        assert len(rows)==600 and len({r['task_id'] for r in rows})==600
        assert Counter(r['domain'] for r in rows)==Counter(hotpotqa=200,twowiki=200,gsm8k=200)
        for r in rows:
            assert r['metadata']['entropy_definition']=='raw_last_layer_logits_v1'
            assert all(math.isfinite(r[k]) for k in ['answer_span_entropy','mean_entropy','em','f1'])
            em,f1,_=score_prediction(r['domain'],r['metadata']['post_rules_output'],r['gold_answer'])
            assert abs(em-r['em'])<1e-10 and abs(f1-r['f1'])<1e-10
        records[key]={r['task_id']:r for r in rows}
        files[key]=hashlib.sha256(p.read_bytes()).hexdigest()
    base=records[base_key]
    metrics={}
    for key,rows in records.items():
        assert set(rows)==set(base)
        domains={d:statistics.mean(r['em'] for r in rows.values() if r['domain']==d) for d in ('hotpotqa','twowiki','gsm8k')}
        metrics[key]={'macro_em':statistics.mean(domains.values()),'worst_domain_em':min(domains.values()),
            'domain_em':domains,'domain_f1':{d:statistics.mean(r['f1'] for r in rows.values() if r['domain']==d) for d in domains},
            'regressions':sum(base[tid]['em']>=.5 and r['em']<.5 for tid,r in rows.items()),
            'improvements':sum(base[tid]['em']<.5 and r['em']>=.5 for tid,r in rows.items()),
            'nonincreasing_entropy_regressions':sum(base[tid]['em']>=.5 and r['em']<.5 and r['answer_span_entropy']<=base[tid]['answer_span_entropy'] for tid,r in rows.items())}
    groups=defaultdict(list)
    for row in selected:
        groups[(row['gate_mode'],str(row['r_max']),row['method'])].append({**row,**metrics[row['snapshot_sha256']]})
    summary=[]
    for (mode,limit,method),rows in groups.items():
        assert len(rows)==3 and {r['seed'] for r in rows}=={43,44,45}
        result={'gate_mode':mode,'r_max':limit,'method':method,'n_seeds':3,
                'selected_policy_ids':[r['policy_id'] for r in sorted(rows,key=lambda r:r['seed'])]}
        for field in ['macro_em','worst_domain_em','regressions','improvements','nonincreasing_entropy_regressions']:
            values=[r[field] for r in rows]
            result[field+'_mean']=statistics.mean(values)
            result[field+'_sd']=statistics.stdev(values)
        summary.append(result)
    report={'stage':'audited_final_mapping','cohort':'A100 fresh complete cohort, no historical GPU cache reuse',
            'historical_final_already_opened':True,'scope':'Post-main sensitivity analysis, not fresh blind confirmatory evaluation',
            'selection_sha256':receipt['selection_sha256'],'baseline_macro_em':metrics[base_key]['macro_em'],
            'baseline_worst_domain_em':metrics[base_key]['worst_domain_em'],'rows':summary,'new_api_calls':0}
    write_json(output/'pareto_summary.json',report)
    write_json(output/'A1_revived_by_rmax.json',summary)
    write_json(cohort/'independent_audit.json',{'passed':True,'source_sha256':files,'rescored_rows':600*len(files),
               'selection_points':len(selected),'selection_unchanged':True,'score_checks':'EM/F1 independently recomputed from saved post-rule output and gold'})
    table=['\\begin{tabular}{llrrrr}','\\hline','Method & $r_{max}$ & Macro EM & Worst EM & Regressions & Improvements \\\\','\\hline']
    for row in summary:
        if row['gate_mode']!='worst_domain_tolerance_0.025':continue
        method=row['method'].replace('_','\\_')
        table.append(f"{method} & {row['r_max']} & {row['macro_em_mean']*100:.2f} & {row['worst_domain_em_mean']*100:.2f} & {row['regressions_mean']:.2f} & {row['improvements_mean']:.2f} \\\\")
    table+=['\\hline','\\end{tabular}']
    (output/'pareto_table.tex').write_text('\n'.join(table)+'\n')
    return report


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads((output/'pareto_summary.json').read_text())
    rows=report['rows']
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,metric,title in zip(axes,['macro_em_mean','worst_domain_em_mean'],['Macro EM','Worst-domain EM']):
        for method in dict.fromkeys(r['method'] for r in rows):
            rs=[r for r in rows if r['gate_mode']=='worst_domain_tolerance_0.025' and r['method']==method]
            ax.plot([r['regressions_mean'] for r in rs],[100*r[metric] for r in rs],marker='o',markersize=3,label=method)
        ax.set(xlabel='Mean final regressions (600 tasks)',ylabel=title+' (%)',title=title)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='best')
    directory=output/'figures'
    directory.mkdir(exist_ok=True)
    fig.savefig(directory/'pareto_safety_utility.pdf')
    fig.savefig(directory/'pareto_safety_utility.png',dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--plot',action='store_true')
    a=p.parse_args()
    if not a.plot_only:
        report=audit_and_report(a.output)
        print(json.dumps({'audited':True,'summary_rows':len(report['rows']),'baseline_macro_em':report['baseline_macro_em']}))
    if a.plot or a.plot_only:plot(a.output)


if __name__=='__main__':main()
