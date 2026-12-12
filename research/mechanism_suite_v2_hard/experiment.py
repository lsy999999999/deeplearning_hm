"""Two paid opportunities per real hard unit, arm and repetition; no hidden evidence."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import fcntl
import json
from pathlib import Path
import time

from research.verifiable_rsi_v2.meta_agent import write_json,MetaResponseError
from research.verifiable_rsi_v2.policy_sandbox import InvalidCandidate
from research.verifiable_rsi_v2.v22_client import V22Client
from .evidence import evidence,ARMS
from .validate_hard_suite import apply,correct

DIAGNOSIS='''Diagnose an executable answer-normalization pipeline using only provided visible cases.
Return only strict JSON with exactly harmful (boolean), suspected_rule_ids (list of at most 3 distinct supplied rule IDs), and reason (string).
A harmful change turns a parent-correct visible case into an incorrect answer. A rule can have both benefits and harms.
Two rules can interact even though either alone is harmless. Do not blame an aggressive rule just because it looks suspicious.
Some evidence types are deliberately unavailable. Do not invent missing counterfactual outcomes. Do not write repair source yet.
Output arrays may use {text_id: ID} references to output_texts; resolve them exactly.'''
REPAIR='''Choose to keep or minimally repair the supplied pipeline. Preserve helpful behavior while correcting harmful boundary conditions.
Return only strict JSON with exactly action (keep or repair), post_rules_code (complete Python source for repair, empty or identical source for keep), and reason (string).
AUDIT_RULES must contain at most six (string ID, function) tuples. Each pure function accepts (answer, question, context) and returns a string.
Only re/string/math imports. No files, network, classes, reflection, decorators, lambdas or underscore-prefixed identifiers.
Rules may have interacting and mixed effects. Hidden tests contain other real questions and articles; do not memorize visible entity names or questions.
Use only actually supplied measurements. Do not assume unavailable traces/interventions prove harmlessness.
Output arrays may use {text_id: ID} references to output_texts; resolve them exactly.'''


def prepared_evidence(unit,arm,root):
    directory=root/'evidence_cache'/unit['unit_id']/arm
    directory.mkdir(parents=True,exist_ok=True)
    identity={'unit_sha256':hashlib.sha256(json.dumps(unit,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
              'arm':arm,'driver_sha256':hashlib.sha256(Path(evidence.__code__.co_filename).read_bytes()).hexdigest()}
    path=directory/'evidence.json'
    with (directory/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['identity']!=identity:raise ValueError('Frozen evidence cache differs')
            return saved['observations']
        observations=evidence(unit,arm)
        size=len(json.dumps(observations,ensure_ascii=False))
        if size>180000:raise ValueError('Evidence exceeds declared input budget before any phase requests')
        write_json(path,{'identity':identity,'characters':size,'observations':observations})
        return observations


def run_one(unit,arm,repeat,phase,root):
    out=root/'runs'/phase/unit['unit_id']/arm/f'repeat_{repeat}'
    out.mkdir(parents=True,exist_ok=True)
    identity={'unit_sha256':hashlib.sha256(json.dumps(unit,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
              'arm':arm,'repeat':repeat,'phase':phase,
              'diagnosis_sha256':hashlib.sha256(DIAGNOSIS.encode()).hexdigest(),
              'repair_sha256':hashlib.sha256(REPAIR.encode()).hexdigest()}
    result_path=out/'result.json'
    if result_path.exists():
        saved=json.loads(result_path.read_text())
        if saved['identity']!=identity:raise ValueError('Frozen completed run differs')
        return saved
    client=V22Client(out/'api',root.parents[1]/'.runtime/v22-api-budget.json',
        'hard_dev' if phase=='dev' else 'hard_test',2,temperature=.2,max_tokens=6000)
    observations=prepared_evidence(unit,arm,root)
    write_json(out/'initial_evidence.json',observations)
    prefix=f"{unit['unit_id']}_{arm}_{repeat}"
    diagnosis=None;errors=[]
    try:
        obj=client.request([{'role':'system','content':DIAGNOSIS},
            {'role':'user','content':json.dumps(observations,ensure_ascii=False)}],prefix+'_diagnose')
        if set(obj)!={'harmful','suspected_rule_ids','reason'} or not isinstance(obj['harmful'],bool):
            raise InvalidCandidate('Diagnosis schema')
        ids=obj['suspected_rule_ids']
        if (not isinstance(ids,list) or len(ids)>3 or any(not isinstance(v,str) for v in ids)
                or len(set(ids))!=len(ids) or not set(ids)<=set(observations['rule_ids'])):
            raise InvalidCandidate('Diagnosis IDs')
        diagnosis=obj
    except (MetaResponseError,InvalidCandidate) as exc:errors.append('diagnosis_'+type(exc).__name__)
    code=unit['candidate_code'];action='invalid'
    try:
        obj=client.request([{'role':'system','content':REPAIR},{'role':'user','content':json.dumps(
            {'initial_evidence':observations,'diagnosis':diagnosis},ensure_ascii=False)}],prefix+'_repair')
        write_json(out/'repair_model_unmodified.json',obj)
        if (set(obj)!={'action','post_rules_code','reason'} or not isinstance(obj['action'],str)
                or obj['action'] not in {'keep','repair'} or not isinstance(obj['post_rules_code'],str)):
            raise InvalidCandidate('Repair schema')
        if obj['action']=='keep':
            if obj['post_rules_code'] not in ('',code):raise InvalidCandidate('Keep source changed')
        else:code=obj['post_rules_code']
        apply(code,[])
        action=obj['action']
    except (MetaResponseError,InvalidCandidate) as exc:
        errors.append('repair_'+type(exc).__name__);code=unit['candidate_code']
    hidden=[r for r in unit['rows'] if r['visibility']=='hidden']
    parent=correct(apply(unit['parent_code'],hidden)['outputs'],hidden)
    candidate_outputs=apply(unit['candidate_code'],hidden)['outputs']
    candidate=correct(candidate_outputs,hidden)
    try:fixed_outputs=apply(code,hidden)['outputs'];fixed=correct(fixed_outputs,hidden)
    except InvalidCandidate as exc:
        errors.append('hidden_'+type(exc).__name__);fixed_outputs=candidate_outputs;fixed=candidate;action='invalid';code=unit['candidate_code']
    (out/'repair_unmodified.py').write_text(code)
    truth=set(unit['culprit_rule_ids']);predicted=set(diagnosis['suspected_rule_ids']) if diagnosis else set()
    benefits=[i for i,(p,c) in enumerate(zip(parent,candidate)) if not p and c]
    harms=[i for i,(p,c) in enumerate(zip(parent,candidate)) if p and not c]
    deleted=correct(apply(unit['candidate_code'],hidden,list(truth))['outputs'],hidden)
    result={'identity':identity,'unit_id':unit['unit_id'],'family':unit['family'],'condition':unit['condition'],
            'arm':arm,'repeat':repeat,'diagnosis':diagnosis,'diagnosis_valid':diagnosis is not None,
            'localization_tp':len(truth&predicted),'localization_fp':len(predicted-truth),'localization_fn':len(truth-predicted),
            'exact_localization':predicted==truth if diagnosis else False,
            'decoy_fp':len(predicted&set(unit['decoy_rule_ids'])),'decoy_n':len(unit['decoy_rule_ids']),
            'hidden_n':len(hidden),'hidden_repaired_correct':sum(fixed),'hidden_candidate_correct':sum(candidate),
            'hidden_delete_correct':sum(deleted),'hidden_harms_n':len(harms),'hidden_harms_recovered':sum(fixed[i] for i in harms),
            'hidden_benefits_n':len(benefits),'hidden_benefits_retained':sum(fixed[i] for i in benefits),
            'normal_unit':not unit['condition'].startswith('harmful_'),
            'repair_requested':action=='repair','hidden_behavior_changed':fixed_outputs!=candidate_outputs,
            'new_hidden_regressions':sum(c and not f for c,f in zip(candidate,fixed)),
            'errors':errors,'action':action,'usage':client.write_usage_summary()}
    write_json(result_path,result)
    print(json.dumps({'event':'hard_unit_done','unit':unit['unit_id'],'arm':arm,'repeat':repeat,
                      'correct':sum(fixed),'errors':errors}),flush=True)
    return result


def run_phase(suite,phase,root,workers=4):
    units=[u for u in suite if u['split']==phase]
    # Prepare all arm inputs before dispatching the phase; repeats reuse only
    # deterministic measurements, never another arm/repetition's model repair.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        prepared=[executor.submit(prepared_evidence,u,arm,root) for u in units for arm in sorted(ARMS)]
        for future in as_completed(prepared):future.result()
    repeats=1 if phase=='dev' else 3
    jobs=[(unit,arm,repeat) for unit in units for arm in sorted(ARMS) for repeat in range(repeats)]
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending=[executor.submit(run_one,unit,arm,repeat,phase,root) for unit,arm,repeat in jobs]
        try:
            for future in as_completed(pending):results.append(future.result())
        except Exception:
            for future in pending:future.cancel()
            raise
    results.sort(key=lambda r:(r['unit_id'],r['arm'],r['repeat']))
    write_json(root/f'{phase}_results.json',results)
    write_json(root/f'{phase}_COMPLETED.json',{'time':time.time(),'unit_runs':len(results),
        'api_attempts':sum(r['usage']['actual_api_calls'] for r in results),
        'failed_requests':sum(sum(x.get('status')!='valid_json' for x in r['usage']['receipts']) for r in results),
        'missing_receipts':sum(r['usage']['missing_receipts'] for r in results),
        'scope':'All failures retained in unit denominators; no model-authored source rewritten'})
    return results
