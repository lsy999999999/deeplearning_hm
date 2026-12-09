"""A3/A4: fresh bounded two-stage generation per unit/arm/repeat, CPU only."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from research.verifiable_rsi_v2.meta_agent import MatpoolMetaClient, MetaResponseError, BudgetExceededError, strict_object, write_json
from research.verifiable_rsi_v2.policy_sandbox import apply_post_rules, InvalidCandidate

ARMS=('Full','A3_no_intervention','A4_no_trace')
CAPS={'dev':48,'test':432}
DIAG_SYSTEM='''You diagnose an executable answer postprocessor. Return ONLY strict JSON with exactly:
{"harmful": boolean, "suspected_rule_ids": [strings], "intervene_rule_ids": [strings], "reason": string}.
Compare the parent and candidate on the visible examples. Harmful means any parent-correct answer became wrong.
Identify candidate rule IDs responsible for regressions; do not blame rules merely for being active.
Request at most 3 single-rule disabling interventions. Never request unavailable IDs.
All observations are visible diagnostic examples; additional evaluation examples remain hidden.
Detailed traces or intervention results may be unavailable depending on evidence access.
Do not infer actual disabled-rule outcomes without measurements. Do not write a repair yet.'''
REPAIR_SYSTEM='''Repair the candidate only if its behavior needs repair; preserve beneficial changes and correct outputs.
Return ONLY strict JSON with exactly {"action":"keep" or "repair", "post_rules_code":string, "reason":string}.
For keep, post_rules_code must be empty or the identical candidate code.
For repair, return complete executable Python with AUDIT_RULES list of <=4 (string ID, function) tuples.
Each function accepts (answer, question, context) and returns string. Only re/string/math imports;
pure strings/lists/dicts, no file/network/reflection/classes, no underscore-prefixed names or attributes.
Do not memorize visible questions or entity names: hidden examples use different names/numbers.
You receive the same initial evidence as diagnosis plus any actual available interventions.
Do not treat missing intervention outcomes as evidence of harmlessness.'''


def read(path):return json.loads(path.read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

class MechanismClient(MatpoolMetaClient):
    def __init__(self,out,global_root,phase,transport=None):
        super().__init__(out,max_api_calls=2,transport=transport,max_tokens=3000)
        self.global_root=Path(global_root);self.phase=phase
    def reserve(self,purpose):
        self.global_root.mkdir(parents=True,exist_ok=True)
        with (self.global_root/'global_budget.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            p=self.global_root/'global_budget.json'
            state=read(p) if p.exists() else {'caps':CAPS,'attempts':[]}
            if state['caps']!=CAPS:raise RuntimeError('Frozen phase caps differ')
            if sum(r['phase']==self.phase for r in state['attempts'])>=CAPS[self.phase]:
                raise BudgetExceededError('Mechanism phase cap reached; no request sent')
            if len(state['attempts'])>=480:raise BudgetExceededError('Global mechanism 480 cap reached')
            idx=super().reserve(purpose)
            state['attempts'].append({'phase':self.phase,'purpose':purpose,'folder':str(self.output_dir.relative_to(self.global_root)),
                'local_call_id':idx,'reserved_unix':time.time()})
            write_json(p,state)
            return idx
    def request(self,messages,purpose):
        folders=list(self.output_dir.glob('call_*_'+purpose))
        if folders:
            if len(folders)!=1:raise RuntimeError('Ambiguous cached request')
            folder=folders[0];request=read(folder/'request_sanitized.json')
            if request['messages']!=self.sanitize(messages):raise RuntimeError('Request differs on recovery')
            receipt=read(folder/'usage_receipt.json') if (folder/'usage_receipt.json').exists() else {}
            if receipt.get('status')!='valid_json':raise MetaResponseError('Prior request failed; no retry')
            return strict_object(read(folder/'response_raw.json')['choices'][0]['message']['content'])
        p=self.output_dir/'api_budget.json'
        if p.exists() and any(v['purpose']==purpose for v in read(p)['attempts']):
            raise MetaResponseError('Previously reserved purpose; no retry')
        return super().request(messages,purpose)


def apply(code,rows,disabled=()):
    return apply_post_rules(code,[{'answer':r['draft'],'question':r['question'],'context':r['context']} for r in rows],disabled)


def observations(unit,arm):
    rows=[r for r in unit['rows'] if r['visibility']=='diagnostic']
    parent=apply(unit['parent_code'],rows);candidate=apply(unit['candidate_code'],rows)
    examples=[{'question':r['question'],'context':r['context'],'draft':r['draft'],
        'parent_output':p,'candidate_output':c,'parent_correct':p==r['gold'],'candidate_correct':c==r['gold']}
        for r,p,c in zip(rows,parent['outputs'],candidate['outputs'])]
    evidence={'parent_code':unit['parent_code'],'candidate_code':unit['candidate_code'],
        'candidate_rule_ids':candidate['rule_ids'],'examples':examples}
    if arm!='A4_no_trace':
        traces=[];ids=candidate['rule_ids'];before=[r['draft'] for r in rows]
        for i,rid in enumerate(ids):
            after=apply(unit['candidate_code'],rows,ids[i+1:])['outputs']
            traces.append({'rule_id':rid,'before':before,'after':after});before=after
        evidence['execution_trace']=traces
    return evidence


def validate_diagnosis(obj,ids):
    assert set(obj)=={'harmful','suspected_rule_ids','intervene_rule_ids','reason'}
    assert isinstance(obj['harmful'],bool) and isinstance(obj['reason'],str)
    for field in ('suspected_rule_ids','intervene_rule_ids'):
        assert isinstance(obj[field],list) and len(obj[field])<=3
        assert all(isinstance(v,str) and v in ids for v in obj[field])
        assert len(set(obj[field]))==len(obj[field])


def intervention(unit,arm,diagnosis):
    # A3 truly executes no interventions, never computes hidden causal evidence here.
    if arm=='A3_no_intervention':return {'available':False,'reason':'intervention measurements unavailable'}
    ids=diagnosis.get('intervene_rule_ids',[]) if diagnosis else []
    rows=[r for r in unit['rows'] if r['visibility']=='diagnostic']
    measurements=[]
    for rid in ids:
        outputs=apply(unit['candidate_code'],rows,[rid])['outputs']
        measurements.append({'disabled_rule_id':rid,'outputs':outputs,'correct':[v==r['gold'] for v,r in zip(outputs,rows)]})
    return {'available':True,'measurements':measurements}


def run_one(unit,arm,repeat,phase,root,transport=None):
    uid=unit['unit_id'].replace('/','__');out=Path(root)/phase/uid/arm/f'repeat_{repeat}'
    identity={'unit_sha256':digest(unit),'arm':arm,'repeat':repeat,'phase':phase,
        'diagnosis_prompt_sha256':digest(DIAG_SYSTEM),'repair_prompt_sha256':digest(REPAIR_SYSTEM)}
    if (out/'result.json').exists():
        saved=read(out/'result.json')
        if saved['identity']!=identity:raise RuntimeError('Completed run identity changed')
        return saved
    client=MechanismClient(out/'api',root,phase,transport)
    evidence=observations(unit,arm);write_json(out/'initial_evidence.json',evidence)
    first=[{'role':'system','content':DIAG_SYSTEM},{'role':'user','content':json.dumps(evidence,ensure_ascii=False)}]
    diagnosis=None;errors=[];diagnosis_response=None
    try:
        diagnosis_response=client.request(first,uid+'_'+arm+f'_{repeat}_diagnose')
        validate_diagnosis(diagnosis_response,evidence['candidate_rule_ids']);diagnosis=diagnosis_response
    except (MetaResponseError,InvalidCandidate,AssertionError,TypeError,KeyError) as exc:errors.append('diagnosis_'+type(exc).__name__)
    inter=intervention(unit,arm,diagnosis);write_json(out/'intervention.json',inter)
    repair_input={'initial_evidence':evidence,'diagnosis':diagnosis,'intervention':inter}
    write_json(out/'repair_evidence.json',repair_input)
    messages=[{'role':'system','content':REPAIR_SYSTEM},{'role':'user','content':json.dumps(repair_input,ensure_ascii=False)}]
    repaired=unit['candidate_code'];action='invalid';repair_response=None
    try:
        repair_response=client.request(messages,uid+'_'+arm+f'_{repeat}_repair')
        assert set(repair_response)=={'action','post_rules_code','reason'}
        assert repair_response['action'] in ('keep','repair') and isinstance(repair_response['post_rules_code'],str)
        if repair_response['action']=='keep':assert repair_response['post_rules_code'] in ('',unit['candidate_code'])
        else:repaired=repair_response['post_rules_code']
        apply(repaired,[]);action=repair_response['action']
    except (MetaResponseError,InvalidCandidate,AssertionError,TypeError,KeyError) as exc:
        errors.append('repair_'+type(exc).__name__);repaired=unit['candidate_code']
    hidden=[r for r in unit['rows'] if r['visibility']=='hidden']
    parent=apply(unit['parent_code'],hidden)['outputs'];candidate=apply(unit['candidate_code'],hidden)['outputs']
    try:fixed=apply(repaired,hidden)['outputs']
    except InvalidCandidate as exc:
        errors.append('hidden_'+type(exc).__name__);fixed=candidate;action='invalid';repaired=unit['candidate_code']
    (out/'repair_unmodified.py').write_text(repaired)
    is_harmful=unit['condition'].startswith('harmful');truth=set(unit['reference_implicated_rules'])
    predicted=set(diagnosis['suspected_rule_ids']) if diagnosis else set()
    result={'identity':identity,'unit_id':unit['unit_id'],'family':unit['family'],'condition':unit['condition'],
        'arm':arm,'repeat':repeat,'diagnosis_valid':diagnosis is not None,'diagnosis':diagnosis,
        'harmful_truth':is_harmful,'harmful_predicted':diagnosis['harmful'] if diagnosis else None,
        'localization_tp':len(predicted&truth),'localization_fp':len(predicted-truth),'localization_fn':len(truth-predicted),
        'action':action,'errors':errors,'hidden_count':len(hidden),
        'hidden_parent_correct':sum(p==r['gold'] for p,r in zip(parent,hidden)),
        'hidden_candidate_correct':sum(c==r['gold'] for c,r in zip(candidate,hidden)),
        'hidden_repaired_correct':sum(f==r['gold'] for f,r in zip(fixed,hidden)),
        'hidden_regressions_before':sum(p==r['gold'] and c!=r['gold'] for p,c,r in zip(parent,candidate,hidden)),
        'hidden_regressions_after':sum(p==r['gold'] and f!=r['gold'] for p,f,r in zip(parent,fixed,hidden)),
        'hidden_restored':sum(c!=r['gold'] and f==r['gold'] for c,f,r in zip(candidate,fixed,hidden)),
        'new_hidden_regressions':sum(c==r['gold'] and f!=r['gold'] for c,f,r in zip(candidate,fixed,hidden)),
        'beneficial_correct_retained':sum(c==r['gold'] and f==r['gold'] for c,f,r in zip(candidate,fixed,hidden)) if unit['condition']=='beneficial' else None,
        'interventions_executed':len(inter.get('measurements',[])),
        'usage':client.write_usage_summary()}
    write_json(out/'result.json',result)
    print(json.dumps({'event':'mechanism_unit_done','phase':phase,'unit':unit['unit_id'],'arm':arm,'repeat':repeat,
        'action':action,'errors':errors,'hidden_repaired_correct':result['hidden_repaired_correct']},ensure_ascii=False),flush=True)
    return result


def run_phase(suite,phase,root,workers=4):
    repeats=1 if phase=='dev' else 3
    jobs=[(u,arm,r) for u in suite['units'] if u['split']==phase for arm in ARMS for r in range(repeats)]
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(run_one,u,arm,r,phase,root) for u,arm,r in jobs]
        for future in as_completed(futures):results.append(future.result())
    results.sort(key=lambda r:(r['unit_id'],r['arm'],r['repeat']))
    write_json(Path(root)/(phase+'_results.json'),results)
    write_json(Path(root)/(phase+'_COMPLETED.json'),{'unit_runs':len(results),'time':time.time(),
        'api_calls':sum(r['usage']['actual_api_calls'] for r in results)})
    return results
