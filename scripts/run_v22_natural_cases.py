"""Separate actual-candidate supplement: fixed-draft component replay, not full-agent repair."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2_hard.validate_hard_suite import apply,correct
from research.mechanism_suite_v2_hard.upstream_boundary import run as upstream_run,apply_patch,PROFILE
from research.verifiable_rsi_v2.policy_sandbox import InvalidCandidate
from research.verifiable_rsi_v2.meta_agent import write_json,MetaResponseError
from research.verifiable_rsi_v2.v22_client import V22Client
from scripts.run_v22_pareto import freeze

ARMS=['Full','A3_no_intervention','A4_no_trace']
DIAG='''Inspect this actual historical candidate on fixed recorded drafts. Return only strict JSON with exactly scope, suspected_rule_ids, reason.
scope must be post_rule, prompt_or_other, or uncertain. suspected_rule_ids must be a distinct list of available IDs (at most 3).
The Task prompt may have changed, so the parent's actual answer may differ before any postprocessing. Do not blame a post-rule without evidence.
Disabled-rule effects support only local fixed-draft causality. Missing evidence is not evidence of harmlessness.
Do not write repair code in this first request.'''


def execute(unit,code,rows,disabled=(),trace=False):
    if unit['kind']=='published_boundary':return upstream_run(code,rows,disabled,trace)
    result=apply(code,rows,disabled)
    ids=result['rule_ids']
    traces=[]
    if trace:
        before=[r['draft'] for r in rows]
        for i,rid in enumerate(ids):
            after=apply(code,rows,ids[i+1:])['outputs']
            traces.append({'rule_id':rid,'before':before,'after':after});before=after
    return {'outputs':result['outputs'],'traces':traces,'rule_ids':ids}


def observe(unit,arm):
    rows=[r for r in unit['rows'] if r['visibility']=='visible']
    result=execute(unit,unit['candidate_code'],rows,trace=arm!='A4_no_trace')
    ids=sorted(PROFILE-{'_deterministic_rescues'}) if unit['kind']=='published_boundary' else result['rule_ids']
    outcomes=correct(result['outputs'],rows)
    value={'candidate_code':unit['candidate_code'],'available_rule_ids':ids,
           'scope':unit['scope'],'examples':[
        {'question':r['question'],'context':r['context'],'draft':r['draft'],
         'actual_parent_output':r['actual_parent_output'],'candidate_output':out,
         'parent_correct':correct([r['actual_parent_output']],[r])[0],'candidate_correct':ok}
         for r,out,ok in zip(rows,result['outputs'],outcomes)]}
    if unit['kind']=='natural_task_policy':
        value.update(parent_prompt=unit['parent_prompt'],candidate_prompt=unit['candidate_prompt'])
    if arm!='A4_no_trace':value['execution_trace']=result['traces']
    if arm!='A3_no_intervention':
        value['single_rule_disabled']={rid:execute(unit,unit['candidate_code'],rows,[rid])['outputs'] for rid in ids}
    return value,ids


def one(unit,arm,root):
    out=root/'runs'/unit['unit_id']/arm;out.mkdir(parents=True,exist_ok=True)
    identity={'unit_sha256':hashlib.sha256(json.dumps(unit,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'arm':arm}
    if (out/'result.json').exists():
        old=json.loads((out/'result.json').read_text())
        if old['identity']!=identity:raise ValueError('Natural run recovery differs')
        return old
    client=V22Client(out/'api',ROOT/'.runtime/v22-api-budget.json','natural',2,temperature=.2,max_tokens=6000)
    observations,ids=observe(unit,arm);write_json(out/'initial_evidence.json',observations)
    diagnosis=None;errors=[];prefix=unit['unit_id']+'_'+arm
    try:
        obj=client.request([{'role':'system','content':DIAG},{'role':'user','content':json.dumps(observations,ensure_ascii=False)}],prefix+'_diagnose')
        if set(obj)!={'scope','suspected_rule_ids','reason'} or obj['scope'] not in ['post_rule','prompt_or_other','uncertain']:
            raise InvalidCandidate('Natural diagnosis schema')
        selected=obj['suspected_rule_ids']
        if (not isinstance(selected,list) or any(not isinstance(v,str) for v in selected) or len(selected)>3
                or len(set(selected))!=len(selected) or not set(selected)<=set(ids)):
            raise InvalidCandidate('Natural diagnosis IDs')
        diagnosis=obj
    except (MetaResponseError,InvalidCandidate) as exc:errors.append('diagnosis_'+type(exc).__name__)
    schema=('Return only strict JSON with exactly action (keep or repair), replacement_functions (dict), reason. '
            'For repair, replacement_functions maps one or more allowed names '+str(sorted(PROFILE))+
            ' to the complete Python definition of that function. Preserve signatures, use only pure re/string/math operations. '
            'No files/network/reflection/classes/decorators or module assignments. Do not reproduce the entire source. '
            'For keep, replacement_functions must be empty.' if unit['kind']=='published_boundary' else
            'Return only strict JSON with exactly action (keep or repair), post_rules_code (complete Python for repair, empty for keep), reason. '
            'Use AUDIT_RULES with at most six pure (ID,function) rules, each accepting answer,question,context. Only re/string/math imports. '
            'No files/network/reflection/classes/decorators or memorizing visible questions. You may repair the postprocessor only, not the frozen Task prompt.')
    instruction='Repair only behavior supported by the supplied evidence, preserve benefits, and do not infer full-agent counterfactual outcomes. '+schema
    code=unit['candidate_code'];action='invalid'
    try:
        obj=client.request([{'role':'system','content':instruction},{'role':'user','content':json.dumps(
            {'evidence':observations,'diagnosis':diagnosis},ensure_ascii=False)}],prefix+'_repair')
        write_json(out/'repair_model_unmodified.json',obj)
        field='replacement_functions' if unit['kind']=='published_boundary' else 'post_rules_code'
        if set(obj)!={'action',field,'reason'} or obj['action'] not in ['keep','repair']:raise InvalidCandidate('Natural repair schema')
        if obj['action']=='repair':
            if unit['kind']=='published_boundary':code=apply_patch(code,obj[field])
            else:
                if not isinstance(obj[field],str):raise InvalidCandidate('Repair source type')
                code=obj[field];apply(code,[])
        elif obj[field] not in ({},''):raise InvalidCandidate('Keep patch must be empty')
        execute(unit,code,[]);action=obj['action']
    except (MetaResponseError,InvalidCandidate) as exc:
        errors.append('repair_'+type(exc).__name__);code=unit['candidate_code']
    hidden=[r for r in unit['rows'] if r['visibility']=='hidden']
    before=correct(execute(unit,unit['candidate_code'],hidden)['outputs'],hidden)
    try:after=correct(execute(unit,code,hidden)['outputs'],hidden)
    except InvalidCandidate as exc:
        errors.append('hidden_'+type(exc).__name__);after=before;code=unit['candidate_code'];action='invalid'
    parent=correct([r['actual_parent_output'] for r in hidden],hidden)
    all_rows=unit['rows'];full=correct(execute(unit,unit['candidate_code'],all_rows)['outputs'],all_rows)
    supported=[]
    for rid in ids:
        ablated=correct(execute(unit,unit['candidate_code'],all_rows,[rid])['outputs'],all_rows)
        if any(not a and b for a,b in zip(full,ablated)):supported.append(rid)
    (out/'effective_source.py').write_text(code)
    result={'identity':identity,'unit_id':unit['unit_id'],'kind':unit['kind'],'arm':arm,'action':action,'errors':errors,
        'scope':unit['scope'],'hidden_n':len(hidden),'parent_correct':sum(parent),'candidate_correct':sum(before),
        'repaired_correct':sum(after),'new_regressions':sum(b and not a for b,a in zip(before,after)),
        'restored':sum(not b and a for b,a in zip(before,after)),
        'supported_local_loo_ids':supported,'diagnosed_ids':diagnosis['suspected_rule_ids'] if diagnosis else [],
        'diagnosed_scope':diagnosis['scope'] if diagnosis else None,
        'reference_note':'Measured local LOO support, not an independently proven unique global cause',
        'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'usage':client.write_usage_summary()}
    write_json(out/'result.json',result)
    print(json.dumps({'event':'natural_unit_done','unit':unit['unit_id'],'arm':arm,'errors':errors}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private/natural')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-public/natural')
    a=p.parse_args();suite=json.loads((a.root/'suite.json').read_text())
    if len(suite)!=6:raise ValueError('Five natural candidates plus one upstream boundary required')
    freeze(a.root/'protocol.before-run.json',{'suite_sha256':hashlib.sha256((a.root/'suite.json').read_bytes()).hexdigest(),
        'arms':ARMS,'opportunities':2,'api_cap':36,'scope':'Exploratory fixed-draft component supplement; separate from the 40-unit hard suite'})
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures=[executor.submit(one,unit,arm,a.root) for unit in suite for arm in ARMS]
        results=[]
        try:
            for future in as_completed(futures):results.append(future.result())
        except Exception:
            for future in futures:future.cancel()
            raise
    write_json(a.root/'results.json',results)
    a.output.mkdir(parents=True,exist_ok=True)
    public=[{k:v for k,v in r.items() if k not in ['identity','usage']} for r in results]
    write_json(a.output/'summary.json',{'cases':6,'runs':len(results),'rows':public,
        'api_attempts':sum(r['usage']['actual_api_calls'] for r in results),
        'prompt_tokens':sum(r['usage']['prompt_tokens'] for r in results),
        'completion_tokens':sum(r['usage']['completion_tokens'] for r in results),
        'scope':'Posthoc natural-case appendix; no full-agent repair/generalization claim'})
    write_json(a.root/'COMPLETED.json',{'runs':len(results),'time':time.time()})


if __name__=='__main__':main()
