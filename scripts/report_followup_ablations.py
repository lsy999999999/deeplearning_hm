"""Audit and export completed ablations; private inputs/API messages never exported."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2.experiment import observations,intervention,apply,digest,ARMS
from research.verifiable_rsi_v2.meta_agent import write_json


def read(p):return json.loads(p.read_text())
def ratio(a,b):return a/b if b else None

def summarize(rows):
    harms=[r for r in rows if r['harmful_truth']];others=[r for r in rows if not r['harmful_truth']]
    tp=sum(r['harmful_predicted'] is True for r in harms);fp=sum(r['harmful_predicted'] is True for r in others)
    ltp=sum(r['localization_tp'] for r in rows);lfp=sum(r['localization_fp'] for r in rows);lfn=sum(r['localization_fn'] for r in rows)
    benign=[r for r in rows if r['condition']=='beneficial'];neutral=[r for r in rows if r['condition']=='not_triggered']
    return {'unit_runs':len(rows),'harmful_runs':len(harms),'nonharmful_runs':len(others),
        'diagnosis_coverage':ratio(sum(r['diagnosis_valid'] for r in rows),len(rows)),
        'harmful_precision':ratio(tp,tp+fp),'harmful_recall':ratio(tp,len(harms)),
        'harmful_fpr':ratio(fp,len(others)), 'localization_precision':ratio(ltp,ltp+lfp),
        'localization_recall':ratio(ltp,ltp+lfn),
        'harmful_hidden_recovery':ratio(sum(r['hidden_restored'] for r in harms),sum(r['hidden_regressions_before'] for r in harms)),
        'beneficial_retention':ratio(sum(r['beneficial_correct_retained'] for r in benign),sum(r['hidden_candidate_correct'] for r in benign)),
        'neutral_misrepair_rate':ratio(sum(r['new_hidden_regressions']>0 for r in neutral),len(neutral)),
        'neutral_edit_rate':ratio(sum(r['action']=='repair' for r in neutral),len(neutral)),
        'nonharmful_hidden_regressions':sum(r['new_hidden_regressions'] for r in others),
        'hidden_accuracy':ratio(sum(r['hidden_repaired_correct'] for r in rows),sum(r['hidden_count'] for r in rows)),
        'invalid_repair_rate':ratio(sum(r['action']=='invalid' for r in rows),len(rows)),
        'invalid_diagnoses':sum(not r['diagnosis_valid'] for r in rows),
        'interventions_executed':sum(r['interventions_executed'] for r in rows),
        'api_calls':sum(r['usage']['actual_api_calls'] for r in rows),
        'input_tokens':sum(r['usage']['prompt_tokens'] for r in rows),
        'output_tokens':sum(r['usage']['completion_tokens'] for r in rows),
        'sum_api_seconds':sum(r['usage']['api_latency_sec'] for r in rows)}


def audit(private):
    suite=read(private/'suite.json');units={u['unit_id']:u for u in suite['units']};results=read(private/'test_results.json')
    all_results=read(private/'dev_results.json')+results
    checks=0;requests=0
    for r in all_results:
        phase=r['identity']['phase'];u=units[r['unit_id']];arm=r['arm'];uid=r['unit_id'].replace('/','__')
        folder=private/phase/uid/arm/f"repeat_{r['repeat']}"
        e=read(folder/'initial_evidence.json');assert e==observations(u,arm)
        if arm=='A4_no_trace':assert 'execution_trace' not in e
        inter=read(folder/'intervention.json');assert inter==intervention(u,arm,r['diagnosis'])
        if arm=='A3_no_intervention':assert inter['available'] is False and r['interventions_executed']==0
        repair_e=read(folder/'repair_evidence.json');assert repair_e=={'initial_evidence':e,'diagnosis':r['diagnosis'],'intervention':inter}
        for p in (folder/'api').glob('call_*/request_sanitized.json'):
            request=read(p);visible=request['messages'][-1]['content'];requests+=1
            assert all(x['context'] not in visible for x in u['rows'] if x['visibility']=='hidden')
            actual=json.loads(visible)
            assert actual==(repair_e if p.parent.name.endswith('_repair') else e)
        if r['action']=='repair':
            p=next((folder/'api').glob('call_*_repair/response_raw.json'));raw=read(p)
            obj=json.loads(raw['choices'][0]['message']['content'])
            assert (folder/'repair_unmodified.py').read_text()==obj['post_rules_code']
        hidden=[x for x in u['rows'] if x['visibility']=='hidden']
        saved_code=(folder/'repair_unmodified.py').read_text();outputs=apply(saved_code,hidden)['outputs']
        assert sum(v==x['gold'] for v,x in zip(outputs,hidden))==r['hidden_repaired_correct']
        checks+=1
    budget=read(private/'global_budget.json')
    for phase,cap in [('dev',48),('test',432)]:assert sum(v['phase']==phase for v in budget['attempts'])<=cap
    assert len(results)==216 and len(all_results)==240
    assert len(budget['attempts'])==sum(r['usage']['actual_api_calls'] for r in all_results)
    return {'passed':True,'unit_runs_recomputed':checks,'requests_checked':requests,
        'hidden_context_leaks':0,'removed_evidence_leaks':0,'modified_model_repairs':0,
        'phase_budget_caps_verified':True,'protocol_sha256':digest(read(private/'protocol.json'))}


def bootstrap(rows):
    families=sorted({r['family'] for r in rows});out={};rng=random.Random(20261202)
    for arm in ARMS[1:]:
        values=[]
        for family in families:
            full=[r for r in rows if r['family']==family and r['arm']=='Full'];abl=[r for r in rows if r['family']==family and r['arm']==arm]
            values.append(summarize(full)['hidden_accuracy']-summarize(abl)['hidden_accuracy'])
        samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
        out[arm]={'metric':'Full minus ablation hidden accuracy','difference':statistics.mean(values),
            'family_cluster_ci95':[samples[249],samples[9749]],'clusters':len(values),'draws':10000,
            'scope':'Conditional on constructed six families; does not establish unseen semantic-family generalization'}
    return out


def plot(public):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'savefig.dpi':300})
    dest=public/'figures';dest.mkdir(exist_ok=True)
    curve=read(public/'log_replay/A2_gate_summary.json')
    fig,ax=plt.subplots(figsize=(6,4.8))
    labels={'dual':'Parent-weighted dual','spike_only':'Entropy spike only','confident_disagreement_only':'Confident disagreement only','v1':'Unweighted V1'}
    for method,label in labels.items():
        selected=sorted([r for r in curve if r['epsilon']==.05 and r['method']==method],key=lambda r:r['budget_k'])
        ax.plot([r['budget_k'] for r in selected],[100*r['micro_recall'] for r in selected],marker='o',label=label)
    selected=[r for r in curve if r['epsilon']==.05 and r['method']=='dual']
    ax.plot([r['budget_k'] for r in selected],[100*r['random_k_micro_recall'] for r in selected],'k--',label='Random (same maximum k)')
    ax.set(xlabel='Inspection budget k',ylabel='Regression recall (%)',ylim=(0,105));ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'A2_gate_recall.pdf');plt.close(fig)
    summary=read(public/'mechanism/summary.json')['test'];fig,axes=plt.subplots(1,3,figsize=(10,3.4))
    for ax,key,title in zip(axes,['harmful_recall','harmful_hidden_recovery','beneficial_retention'],['Harm detection recall','Hidden harmful recovery','Beneficial retention']):
        bars=ax.bar(range(3),[100*(summary[a][key] or 0) for a in ARMS],color=['#267b9b','#dc8b3e','#8b68a4']);ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2);ax.set_xticks(range(3),['Full','No replay','No trace'],rotation=15);ax.set(title=title,ylim=(0,112),ylabel='%')
    fig.tight_layout();fig.savefig(dest/'A3_A4_mechanism.pdf');plt.close(fig)
    a6=read(public/'log_replay/SUMMARY.json');fig,ax=plt.subplots(figsize=(5,3.8));bars=ax.bar(['Full acceptance','A6: gate off','Score only'],[a6['A6_default_accepted'],a6['A6_gate_off_accepted'],a6['score_only_bad_accepted']],color=['#267b9b','#dc8b3e','#8b68a4']);ax.bar_label(bars,padding=3);ax.set_ylim(0,12.5);ax.set(ylabel='Accepted regressing candidates',title='Same candidate / same actual parent');fig.tight_layout();fig.savefig(dest/'A6_bad_acceptance.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path,default=ROOT/'results/qwen2.5-7b-followup-ablations-private/mechanism')
    p.add_argument('--public',type=Path,default=ROOT/'results/qwen2.5-7b-followup-ablations-public');p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    if a.plot_only:plot(a.public);return
    for phase in ('dev','test'):
        if not (a.private/(phase+'_COMPLETED.json')).exists():raise SystemExit('Both phases must complete')
    verification=audit(a.private);public=a.public/'mechanism';public.mkdir(parents=True,exist_ok=True)
    grouped={phase:{arm:summarize([r for r in read(a.private/(phase+'_results.json')) if r['arm']==arm]) for arm in ARMS} for phase in ('dev','test')}
    write_json(public/'summary.json',grouped);write_json(public/'independent_audit.json',verification)
    for name in ('validation.json','protocol.json','heldout_ready.json','dev_COMPLETED.json','test_COMPLETED.json'):
        shutil.copy2(a.private/name,public/name)
    rows=read(a.private/'test_results.json');write_json(public/'family_cluster_bootstrap.json',bootstrap(rows))
    write_json(public/'family_summary.json',{f:{arm:summarize([r for r in rows if r['family']==f and r['arm']==arm]) for arm in ARMS} for f in sorted({r['family'] for r in rows})})
    stripped=[]
    for phase in ('dev','test'):
        for r in read(a.private/(phase+'_results.json')):
            obj={k:v for k,v in r.items() if k not in ('diagnosis','usage')};obj['usage']={k:v for k,v in r['usage'].items() if k!='receipts'};stripped.append(obj)
    write_json(public/'unit_metrics.json',stripped)
    receipts=[]
    for path in a.private.glob('**/api/call_*/usage_receipt.json'):receipts.append(read(path))
    write_json(public/'usage_receipts.json',{'attempts':len(read(a.private/'global_budget.json')['attempts']),'receipts':receipts,
        'model_response_names':sorted({r.get('response_model') for r in receipts if r.get('response_model')}),
        'actual_input_tokens':sum(r.get('prompt_tokens') or 0 for r in receipts),
        'actual_output_tokens':sum(r.get('completion_tokens') or 0 for r in receipts)})
    table=['\\begin{tabular}{lrrrrrr}','\\toprule','Method & Detect R & Locate R & Recover & Retain & FPR & Invalid \\\\','\\midrule']
    lines=['# 六项消融结果','', '[A1/A2/A5/A6同日志报告](log_replay/REPORT_CN.md)','',
        'A3/A4采用12族48修改单元288条构造输入；学习4族仅保留为工程素材、未加入本轮Meta提示，开发2族一次生成，留出6族三次生成。所有组均独立两阶段请求，固定草稿，无新增Qwen推理。','',
        '每单元3条诊断输入、3条隐藏评分输入。隐藏输入只更换实体与数值，保留模板；这衡量模板内迁移，不能声称全新语义泛化。temperature=0的三次请求是重复调用，不等同三种随机温度或三独立训练。','',
        '| 组别 | 有害召回 | 定位召回 | 隐藏有害恢复 | 有益保留 | 非有害FPR | 无效修复 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda v:'N/A' if v is None else f'{v*100:.2f}'
    for arm in ARMS:
        s=grouped['test'][arm];values=[fmt(s[k]) for k in ('harmful_recall','localization_recall','harmful_hidden_recovery','beneficial_retention','harmful_fpr','invalid_repair_rate')]
        lines.append('| '+arm+' | '+' | '.join(v+'%' if v!='N/A' else v for v in values)+' |');table.append(arm.replace('_','\\_')+' & '+' & '.join(values)+' \\\\')
    table+=['\\bottomrule','\\end{tabular}'];(public/'table.tex').write_text('\n'.join(table)+'\n')
    lines+=['','上述指标含失败运行；诊断覆盖率、精确率、误修、逐族成绩、调用数和tokens见mechanism/summary.json。错误不自动重试，模型代码不人工改写。',
        '', 'Full-A3/Full-A4的配对区间按6个留出族聚类Bootstrap 10000次，见family_cluster_bootstrap.json。仅6族且模板构造，区间不代表自然候选上的总体效果。',
        '', 'A2无标签仅指选题，不指后续判定或全流程。A6重放固定候选，不模拟删除门槛后的未来演化。A1为主实验后开发分析，没有新增final选优。',
        '', f"独立审计：{verification['unit_runs_recomputed']}个单元运行复算通过，检查{verification['requests_checked']}个请求，隐藏上下文泄漏0、消融信息夹带0、人工改写补丁0。",'',
        '完整题面、金答案、原始请求、逐题输出及模型补丁只保存本地私有目录。公开源码提供确定性生成与验证入口。']
    intervals=bootstrap(rows)
    lines += ['', '结果解释：去反事实与Full持平，本轮没有观察到反事实接口的增量收益；构造套件存在天花板效应。', '', 'Full相对去轨迹的隐藏总体准确率差值为%.2f个百分点，6族聚类95%%区间为[%.2f, %.2f]，包含零，不能宣称稳定或显著优势。' % (100*intervals['A4_no_trace']['difference'],100*intervals['A4_no_trace']['family_cluster_ci95'][0],100*intervals['A4_no_trace']['family_cluster_ci95'][1])]
    (a.public/'REPORT_CN.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'audit':verification,'test':grouped['test']},ensure_ascii=False))

if __name__=='__main__':main()
