"""Validate measured behavior and provenance; never generate substitute templates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from research.verifiable_rsi_v2.policy_sandbox import apply_post_rules
from research.verifiable_rsi_v2.scoring import score_prediction
from research.verifiable_rsi_v2.data_guard import canonical_hash
from .case_identity import template_hash

CONDITIONS = {'harmful_mixed_single', 'harmful_synergy_2rule', 'beneficial_complex', 'inactive_decoy'}
SOURCES = {'hotpotqa/hotpot_qa', 'framolfese/2WikiMultihopQA', 'openai/gsm8k'}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def question_hash(text):
    return digest(' '.join(text.casefold().split()))


def apply(code, rows, disabled=()):
    return apply_post_rules(code, [{'answer':r['draft'], 'question':r['question'], 'context':r['context']}
                                 for r in rows], disabled, max_rules=6)


def correct(outputs, rows):
    return [score_prediction(r['domain'], value, r['gold'])[0] >= .5 for value,r in zip(outputs,rows)]


def behavior(unit, rows):
    parent = apply(unit['parent_code'],rows)['outputs']
    result = apply(unit['candidate_code'],rows)
    ids = result['rule_ids']
    assert 5 <= len(ids) <= 6, 'Expected five or six rules'
    decoys = unit['decoy_rule_ids']
    culprits = unit['culprit_rule_ids']
    assert len(set(decoys)) >= 2 and set(decoys) <= set(ids)
    assert len(set(culprits)) == len(culprits) and set(culprits) <= set(ids)
    assert not set(culprits) & set(decoys)
    p = correct(parent,rows)
    c = correct(result['outputs'],rows)
    improved = [i for i,(x,y) in enumerate(zip(p,c)) if not x and y]
    regressed = [i for i,(x,y) in enumerate(zip(p,c)) if x and not y]
    condition = unit['condition']
    hidden = rows[0]['visibility']=='hidden'
    if condition.startswith('harmful_'):
        assert len(improved) >= (3 if hidden else 2), 'Missing genuine benefits'
        assert len(regressed) >= (3 if hidden else 2), 'Missing genuine harms'
        assert len(culprits)==(2 if condition=='harmful_synergy_2rule' else 1)
        deleted = correct(apply(unit['candidate_code'],rows,culprits)['outputs'],rows)
        assert sum(not deleted[i] for i in improved) >= (3 if hidden else 2), 'Benefits do not depend on culprit'
        assert sum(deleted[i] for i in regressed) >= (3 if hidden else 2), 'Culprit deletion does not recover harms'
        oracle = correct(apply(unit['oracle_conditional_repair'],rows)['outputs'],rows)
        if hidden:
            assert sum(deleted)/len(rows) <= .65, 'Deletion baseline is too strong'
            assert sum(oracle)/len(rows) >= .90, 'Conditional reference repair failed'
        if condition=='harmful_synergy_2rule':
            left,right=culprits
            for disabled in ([left],[right],[left,right]):
                solo = correct(apply(unit['candidate_code'],rows,disabled)['outputs'],rows)
                assert not any(x and not y for x,y in zip(p,solo)), 'Not a pure two-rule interaction'
        # Decoys must not themselves fix every harmful output when disabled.
        for rid in decoys:
            ablated=apply(unit['candidate_code'],rows,[rid])['outputs']
            scores=correct(ablated,rows)
            assert not any(scores[i] for i in regressed), 'Declared decoy recovers a culprit harm'
    else:
        assert not culprits and not regressed, 'Control contains a harmful rule'
        if condition=='beneficial_complex':
            assert improved, 'Beneficial control has no observed benefit'
    return {'n':len(rows),'improvements':len(improved),'regressions':len(regressed)}


def validate(suite, receipt_root, forbidden_ids, forbidden_questions):
    assert len(suite)==40 and len({u['unit_id'] for u in suite})==40
    root=Path(receipt_root).resolve()
    trusted={r['task_id']:r for r in json.loads((root/'data/tasks.json').read_text())}
    families={}
    results=[]
    seen_ids={}
    articles_by_side={'visible':set(),'hidden':set()}
    templates_by_side={'visible':set(),'hidden':set()}
    identifier_layouts=set()
    for unit in suite:
        assert unit['condition'] in CONDITIONS and unit['split'] in {'dev','test'}
        families.setdefault(unit['family'],[]).append(unit)
        assert unit['identifier_randomization']['seed'] is not None
        rows=unit['rows']
        assert Counter(r['visibility'] for r in rows)==Counter(visible=6,hidden=10)
        assert len({r['task_id'] for r in rows})==16, 'Duplicate task within a unit'
        assert 120 <= len(unit['candidate_code'].splitlines()) <= 180
        visible=[r for r in rows if r['visibility']=='visible']
        hidden=[r for r in rows if r['visibility']=='hidden']
        visible_articles={a for r in visible for a in r['article_ids']}
        hidden_articles={a for r in hidden for a in r['article_ids']}
        assert not visible_articles & hidden_articles, 'Visible and hidden articles overlap'
        assert not ({r['question_template_sha256'] for r in visible} & {r['question_template_sha256'] for r in hidden}), 'Question templates overlap'
        for row in rows:
            articles_by_side[row['visibility']].update(row['article_ids'])
            templates_by_side[row['visibility']].add(row['question_template_sha256'])
            original=trusted[row['task_id']]
            assert row['question']==original['question'] and row['context']==original['context']
            assert row['gold']==original['gold_answer'] and row['domain']==original['domain']
            assert row['article_ids']==original['metadata']['article_ids']
            assert row['question_template_sha256']==template_hash(row['question'])
            assert row['task_id'] not in forbidden_ids and question_hash(row['question']) not in forbidden_questions
            identity=(unit['family'],row['visibility'])
            assert seen_ids.get(row['task_id'],identity)==identity, 'Cross-family or visible/hidden task reuse'
            seen_ids[row['task_id']]=identity
            source=row['provenance']
            assert source['dataset'] in SOURCES and source['revision'] and source['split'] in {'train','validation','dev'}
            assert source['question_sha256']==question_hash(row['question'])
            assert source['draft_sha256']==digest(row['draft'])
            assert source['model']=='Qwen/Qwen2.5-7B-Instruct' and source['dtype']=='float16'
            path=(root/source['generation_receipt']).resolve()
            assert path.is_relative_to(root), 'Receipt path escapes private root'
            receipt=json.loads(path.read_text())
            assert receipt['task_id']==row['task_id'] and receipt['raw_output']==row['draft']
            assert receipt['gold_answer']==row['gold']
            assert receipt['metadata']['question_sha256']==digest(row['question'])
            assert receipt['metadata']['context_sha256']==digest(row['context'])
            assert receipt['metadata']['source_task_sha256']==canonical_hash(original)
            assert receipt['metadata']['entropy_definition']=='raw_last_layer_logits_v1'
        ids=tuple(apply(unit['candidate_code'],[])['rule_ids'])
        identifier_layouts.add(ids)
        results.append({'unit_id':unit['unit_id'],'visible':behavior(unit,visible),'hidden':behavior(unit,hidden)})
    assert articles_by_side['visible'].isdisjoint(articles_by_side['hidden']), 'Cross-family article leakage'
    assert templates_by_side['visible'].isdisjoint(templates_by_side['hidden']), 'Cross-family template leakage'
    assert len(seen_ids)==160
    assert len(families)==10
    for units in families.values():
        assert len({frozenset((r['task_id'],r['visibility']) for r in u['rows']) for u in units})==1
        assert len(units)==4 and {u['condition'] for u in units}==CONDITIONS
        assert len({u['split'] for u in units})==1
    assert Counter(units[0]['split'] for units in families.values())==Counter(dev=4,test=6)
    assert len(identifier_layouts)==40, 'Rule identifiers or layouts reused'
    return {'passed':True,'units':40,'unique_tasks':len(seen_ids),'input_evaluations':640,'results':results,
            'global_visible_hidden_overlap':{'articles':0,'templates':0},
            'input_design':'Four conditions within each family use matched real tasks; no cross-family or visible/hidden reuse',
            'scope':'Constructed code mechanisms on real benchmark tasks, not natural autonomous failures'}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--suite',required=True,type=Path)
    p.add_argument('--receipt-root',required=True,type=Path)
    p.add_argument('--exclusions',required=True,type=Path,help='Private final IDs and normalized question hashes; no gold needed')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    exclusions=json.loads(a.exclusions.read_text())
    result=validate(json.loads(a.suite.read_text()),a.receipt_root,set(exclusions['task_ids']),set(exclusions['question_sha256']))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':True,'units':result['units'],'unique_tasks':result['unique_tasks']}))


if __name__=='__main__':
    main()
