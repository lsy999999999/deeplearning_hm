"""Freeze five actual natural candidates plus the authentic 1390-line upstream bug."""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.verifiable_rsi_v2.meta_agent import write_json
from scripts.run_v22_pareto import freeze


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private/natural')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((ROOT/'configs/study_v2/tasks.json').read_text())
    tasks={t['task_id']:t for t in data['dev_task']}
    requested=[(43,'s43_fixed_r3_candidate'),(43,'s43_self_r3_candidate'),(44,'s44_shared_r2_candidate'),
               (45,'s45_shared_r2_candidate'),(45,'s45_fixed_r3_candidate')]
    units=[]
    for seed,pid in requested:
        base=ROOT/f'results/qwen2.5-7b-followup-main/seed_{seed}'
        entry=next(e for e in json.loads((base/'candidates_pool.json').read_text()) if e['policy_id']==pid)
        paired={r['task_id']:r for r in json.loads((base/f'relative_seed_{pid}.json').read_text())}
        records={r['task_id']:r for r in entry['rollouts']}
        regressions=[tid for tid,r in paired.items() if r['parent_em']>=.5 and r['cand_em']<.5]
        if not regressions:raise ValueError('Requested natural candidate has no observed regression')
        rng=random.Random(seed+len(pid));rest=sorted(set(records)-set(regressions));rng.shuffle(rest)
        visible=regressions[:3]+rest[:6-len(regressions[:3])]
        remaining=regressions[3:]+[tid for tid in rest if tid not in visible]
        hidden=remaining[:10]
        rows=[]
        for visibility,ids in [('visible',visible),('hidden',hidden)]:
            for tid in ids:
                task=tasks[tid];record=records[tid];pair=paired[tid]
                rows.append({'task_id':tid,'question':task['question'],'context':task['context'],
                    'domain':task['domain'],'gold':task['gold_answer'],'draft':record['raw_output'],
                    'actual_parent_output':pair['parent_answer'],'actual_parent_em':pair['parent_em'],
                    'visibility':visibility})
        units.append({'unit_id':pid,'kind':'natural_task_policy','family':pid,'rows':rows,
            'candidate_code':entry['policy']['post_rules_code'],'candidate_prompt':entry['policy']['system_prompt'],
            'parent_prompt':json.loads((base/'policies.json').read_text())['seed_task']['system_prompt'],
            'source_candidate_pool_sha256':hashlib.sha256((base/'candidates_pool.json').read_bytes()).hexdigest(),
            'scope':'Actual cross-domain candidate; post-rule replay fixes raw drafts, prompt causality remains unassigned'})
    upstream=ROOT/'results/upstream-diagnosis-20261129'
    source=(upstream/'source/original.py').read_text()
    if len(source.splitlines())!=1390:raise ValueError('Upstream source differs from published 1390-line asset')
    rows=[]
    for t in json.loads((upstream/'tasks.sealed.json').read_text()):
        observed=json.loads((upstream/f"observed/{t['task_id']}.json").read_text())
        calls=[e for e in observed['boundary']['functions'] if e['function']=='_deterministic_rescues' and e['event']=='call']
        if not calls:continue
        draft=calls[0]['input']['text']
        rows.append({'task_id':t['task_id'],'question':t['question'],'context':t['context'],
            'domain':'hotpotqa','gold':t['expected'],'draft':draft,'actual_parent_output':draft,
            'visibility':'visible' if t['role']=='learning' else 'hidden'})
    focal='5abef05f5542993fe9a41dab'
    for row in rows:
        if row['task_id']==focal:row['visibility']='visible'
    units.append({'unit_id':'upstream_person_truncation','kind':'published_boundary','family':'published_person_truncation',
        'candidate_code':source,'rows':rows,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'scope':'Authentic published function boundary with fixed recorded side-model outputs; no complete-agent counterfactual claim'})
    freeze(a.output/'suite.json',units)
    write_json(a.output/'PREPARED.json',{'units':len(units),'natural_task_candidates':5,'published_source_lines':1390,
        'new_model_calls':0,'scope':'Posthoc natural-case supplement, separate from hard-suite heldout table'})
    print(json.dumps({'prepared_units':len(units),'api_attempt_cap':36}))


if __name__=='__main__':main()
