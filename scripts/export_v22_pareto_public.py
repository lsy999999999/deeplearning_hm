"""Export only aggregate P0 evidence, excluding raw questions, gold and policies."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.meta_agent import write_json


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-pareto-public')
    a=p.parse_args()
    complete=json.loads((a.source/'a100_cohort/EVALUATION_COMPLETED.json').read_text())
    audit=json.loads((a.source/'a100_cohort/independent_audit.json').read_text())
    assert audit['passed'] and complete['snapshots']==7 and audit['selection_points']==336
    a.output.mkdir(parents=True,exist_ok=True)
    approved=['pareto_summary.json','A1_revived_by_rmax.json','pareto_table.tex','protocol.json',
              'selection_by_rmax.before-final.json','selection_frozen_receipt.json','working_point.before-final.json',
              'development_audit.json','dev_candidates_summary.json']
    for name in approved:shutil.copy2(a.source/name,a.output/name)
    for name in ['independent_audit.json','EVALUATION_COMPLETED.json']:
        shutil.copy2(a.source/'a100_cohort'/name,a.output/name)
    figures=a.source/'figures'
    if figures.exists():
        (a.output/'figures').mkdir(exist_ok=True)
        for name in ['pareto_safety_utility.pdf','pareto_safety_utility.png']:
            if (figures/name).exists():shutil.copy2(figures/name,a.output/'figures'/name)
    config=json.loads((a.source/'a100_cohort/run_config.before-final.json').read_text())
    write_json(a.output/'inference_config.json',{k:v for k,v in config.items() if k not in ['reason','historical_results_reused']})
    acceptance=json.loads((a.source/'a100_preflight/acceptance.json').read_text())
    acceptance['scope']='Single/batch FP16 inference acceptance on 24 development tasks'
    write_json(a.output/'inference_acceptance.json',acceptance)
    summary=json.loads((a.source/'pareto_summary.json').read_text())
    rows=summary['rows']
    lines=['# V2.2 P0：退步容忍度与风险聚合敏感性分析','',
           '复用18个已保存开发候选，冻结336个选择点后，对7个去重策略快照进行统一FP16评测，每个600题。',
           '这是主实验后的同候选池敏感性分析；最终题此前已拆封，不作为新的盲测主检验。新增Meta API调用为0。','',
           '| r_max | Full Macro EM | Worst-domain EM | Final regressions |','|---:|---:|---:|---:|']
    for r in rows:
        if r['method']=='Full_RiskComposite_beta0.25' and r['gate_mode']=='worst_domain_tolerance_0.025':
            lines.append(f"| {r['r_max']} | {100*r['macro_em_mean']:.2f}% | {100*r['worst_domain_em_mean']:.2f}% | {r['regressions_mean']:.2f} |")
    lines+=['','r_max=2、beta=.25是已冻结的规格推荐工作点，不能称为最终集选出的最优点。',
            '本目录只包含聚合指标、冻结选择、图表和复现配置；不含题面、金答案、原始逐题轨迹、完整请求或凭据。',
            '阶段状态：P0数值评测和独立复算完成；完整主实验/消融LaTeX报告待P1/P2全部完成后交付。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    hashes={str(p.relative_to(a.output)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in a.output.rglob('*') if p.is_file() and p.name!='PUBLIC_EXPORT.json'}
    write_json(a.output/'PUBLIC_EXPORT.json',{'time':time.time(),'scope':'Aggregate evidence only','file_sha256':hashes,
               'evaluation_complete':True,'formal_reports_complete':False})
    print(json.dumps({'exported_files':len(hashes),'snapshots':7,'selection_points':336}))


if __name__=='__main__':main()
