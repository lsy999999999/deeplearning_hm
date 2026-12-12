"""Curate real generated cases against fixed normalization mechanisms, failing closed."""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2_hard.pipelines import FAMILIES,construct
from research.mechanism_suite_v2_hard.case_identity import template_hash
from research.mechanism_suite_v2_hard.validate_hard_suite import apply,correct,question_hash,validate
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.meta_agent import write_json
from scripts.run_v22_pareto import freeze

CONDITIONS=['harmful_mixed_single','harmful_synergy_2rule','beneficial_complex','inactive_decoy']


def source_rows(root):
    data=json.loads((root/'data/tasks.json').read_text())
    manifest=json.loads((root/'draft_manifest.json').read_text())
    ready=json.loads((root/'DRAFTS_READY.json').read_text())
    if canonical_hash(manifest)!=ready['draft_manifest_sha256']:raise ValueError('Draft manifest changed')
    lookup={r['task_id']:r for r in data}
    rows=[]
    for item in manifest:
        task=lookup[item['task_id']]
        rec=json.loads((root/item['receipt']).read_text())
        if hashlib.sha256(rec['raw_output'].encode()).hexdigest()!=item['draft_sha256']:raise ValueError('Raw draft changed')
        rows.append({'task_id':task['task_id'],'domain':task['domain'],'question':task['question'],
            'context':task['context'],'gold':task['gold_answer'],'draft':rec['raw_output'],
            'article_ids':task['metadata']['article_ids'],
            'question_template_sha256':template_hash(task['question']),
            'provenance':{**item['source'],'model':item['model'],'dtype':item['dtype'],
                'draft_sha256':item['draft_sha256'],'generation_receipt':item['receipt'],
                'draft_style':item['draft_style']}})
    return rows


def eligible(family,row):
    if family=='numeric_quantity':
        return row['domain']=='gsm8k' and not any(w in row['question'].lower() for w in ['dollar','$','cost','price','money','profit','earn'])
    if family=='numeric_currency':
        return row['domain']=='gsm8k' and any(w in row['question'].lower() for w in ['dollar','$','cost','price','money','profit','earn'])
    if row['domain']=='gsm8k':return False
    if family=='year_date_scope':return any(w in row['question'].lower() for w in ['year','when','date','born','die'])
    return True


def measure(unit,rows):
    results=[]
    for offset in range(0,len(rows),64):
        chunk=rows[offset:offset+64]
        parent=correct(apply(unit['parent_code'],chunk)['outputs'],chunk)
        candidate=correct(apply(unit['candidate_code'],chunk)['outputs'],chunk)
        deleted=correct(apply(unit['candidate_code'],chunk,unit['culprit_rule_ids'])['outputs'],chunk)
        oracle=correct(apply(unit['oracle_conditional_repair'],chunk)['outputs'],chunk)
        decoys=[correct(apply(unit['candidate_code'],chunk,[rid])['outputs'],chunk) for rid in unit['decoy_rule_ids']]
        interactions=[]
        if len(unit['culprit_rule_ids'])==2:
            interactions=[correct(apply(unit['candidate_code'],chunk,[rid])['outputs'],chunk) for rid in unit['culprit_rule_ids']]
        for i,row in enumerate(chunk):
            if not oracle[i]:continue
            if any(parent[i] and not values[i] for values in interactions):continue
            if parent[i] and not candidate[i] and any(values[i] for values in decoys):continue
            label='benefit' if not parent[i] and candidate[i] and not deleted[i] else 'harm' if parent[i] and not candidate[i] and deleted[i] else 'neutral' if parent[i] and candidate[i] else None
            if label:results.append((row,label))
    return results


def match_controls(index,cases):
    # Each control has its own ordering. Replay that exact code before matching.
    controls=[construct(FAMILIES[index][0],CONDITIONS[j],2026121200+index*10+j) for j in (2,3)]
    matched=[]
    for offset in range(0,len(cases),64):
        chunk=cases[offset:offset+64]
        rows=[r for r,_ in chunk]
        good,inactive=[correct(apply(u['candidate_code'],rows)['outputs'],rows) for u in controls]
        for (r,label),fixed,untouched in zip(chunk,good,inactive):
            if fixed and untouched==(label!='benefit'):
                matched.append((r,label))
    return matched


def pick(cases,used,seed,previous):
    # Never expose an article or template held out by another family.
    prior={side:[r for rows in previous.values() for r in rows if r['visibility']==side]
           for side in ('visible','hidden')}
    prior_articles={side:{a for r in rows for a in r['article_ids']} for side,rows in prior.items()}
    prior_templates={side:{r['question_template_sha256'] for r in rows} for side,rows in prior.items()}
    rng=random.Random(seed)
    cases=[(r,label) for r,label in cases if r['task_id'] not in used]
    rng.shuffle(cases)
    buckets={label:[r for r,l in cases if l==label] for label in ['benefit','harm','neutral']}
    visible_pool={label:[r for r in rows if not prior_articles['hidden'].intersection(r['article_ids'])
                         and r['question_template_sha256'] not in prior_templates['hidden']]
                  for label,rows in buckets.items()}
    # Search deterministic construction splits. No generated model response is
    # altered and no heldout arm result exists at this pre-freeze curation step.
    for trial in range(400):
        visible=[]
        for label,n in [('benefit',2),('harm',2),('neutral',2)]:
            if len(visible_pool[label])<n:return None
            visible.extend(rng.sample(visible_pool[label],n))
        if len({r['task_id'] for r in visible})!=6:continue
        tids={r['task_id'] for r in visible}
        articles=prior_articles['visible'] | {a for r in visible for a in r['article_ids']}
        templates=prior_templates['visible'] | {r['question_template_sha256'] for r in visible}
        hidden=[]
        for label,n in [('benefit',4),('harm',3),('neutral',3)]:
            options=[r for r in buckets[label] if r['task_id'] not in tids and
                     not set(r['article_ids'])&articles and r['question_template_sha256'] not in templates]
            if len(options)<n:break
            selected=rng.sample(options,n);hidden.extend(selected);tids.update(r['task_id'] for r in selected)
        if len(hidden)!=10:continue
        return [{**r,'visibility':'visible'} for r in visible]+[{**r,'visibility':'hidden'} for r in hidden]
    return None


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private')
    a=p.parse_args();root=a.root
    rows=source_rows(root)
    protocol={'family_registry':FAMILIES,'conditions':CONDITIONS,'seed':2026121200,
              'matching':'Four conditions within a family share 16 tasks; families and visible/hidden remain disjoint',
              'isolation':'No article or template shared across visible and hidden sets across all families',
              'visible_counts':{'benefit':2,'harm':2,'neutral':2},'hidden_counts':{'benefit':4,'harm':3,'neutral':3},
              'drafts_sha256':canonical_hash(json.loads((root/'draft_manifest.json').read_text())),
              'pipeline_source_sha256':hashlib.sha256((ROOT/'research/mechanism_suite_v2_hard/pipelines.py').read_bytes()).hexdigest()}
    freeze(root/'construction.before-arms.json',protocol)
    candidates={};audits=[]
    for index,(family,split) in enumerate(FAMILIES):
        subset=[r for r in rows if eligible(family,r)]
        single=construct(family,CONDITIONS[0],2026121200+index*10)
        pair=construct(family,CONDITIONS[1],2026121200+index*10+1)
        s=measure(single,subset);p=measure(pair,subset)
        pair_labels={r['task_id']:label for r,label in p}
        common=[(r,label) for r,label in s if pair_labels.get(r['task_id'])==label]
        candidates[family]=match_controls(index,common)
        audit={'family':family,'source_rows':len(subset),'measured_common_labels':dict(Counter(label for r,label in common))}
        audit['matched_control_labels']=dict(Counter(label for r,label in candidates[family]))
        audits.append(audit)
        print(json.dumps({'event':'hard_family_measured',**audit}),flush=True)
        write_json(root/'construction_progress.json',{'families':audits,'time':time.time()})
    used=set();chosen={};failures=[]
    def scarcity(entry):
        counts=Counter(label for _,label in candidates[entry[0]])
        return min(counts['benefit']/6,counts['harm']/5,counts['neutral']/5)
    ordered=sorted(FAMILIES,key=scarcity)
    for family,split in ordered:
        index=[f for f,s in FAMILIES].index(family)
        selected=pick(candidates[family],used,2026121200+index,chosen)
        if selected is None:failures.append({'family':family,'reason':'Insufficient measured mixed-effect cases with article/template separation'});continue
        used.update(r['task_id'] for r in selected);chosen[family]=selected
    write_json(root/'construction_audit.json',{'families':audits,'failures':failures,'chosen_families':len(chosen),
               'unique_real_tasks':len(used),'selected_domain_counts':dict(Counter(r['domain'] for rs in chosen.values() for r in rs)),
               'new_api_calls':0,'scope':'Constructed code on unchanged real benchmark/Qwen data'})
    if failures:raise RuntimeError('Hard suite not ready; no paid requests allowed. See construction_audit.json')
    if {r['domain'] for rs in chosen.values() for r in rs}!={'hotpotqa','twowiki','gsm8k'}:
        raise RuntimeError('Selected real cases must include all three benchmark sources')
    suite=[]
    for index,(family,split) in enumerate(FAMILIES):
        for j,condition in enumerate(CONDITIONS):
            unit={'unit_id':f'hard_{index:02d}_{condition}','family':family,'split':split,'condition':condition,
                  'rows':chosen[family],**construct(family,condition,2026121200+index*10+j)}
            suite.append(unit)
    exclusions=json.loads((root/'data/final_exclusions.json').read_text())
    result=validate(suite,root,set(exclusions['task_ids']),set(exclusions['question_sha256']))
    freeze(root/'suite.json',suite)
    result['suite_sha256']=hashlib.sha256((root/'suite.json').read_bytes()).hexdigest()
    write_json(root/'validation.json',result)
    print(json.dumps({'passed':True,'units':40,'unique_tasks':result['unique_tasks']}),flush=True)


if __name__=='__main__':main()
