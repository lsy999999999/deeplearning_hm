"""Eight-round fixed/self evolution under the frozen bounded-risk working point."""
from __future__ import annotations

from dataclasses import replace
import difflib
import hashlib
import json
from pathlib import Path
import time

from .aggregators import build_paired_deltas,aggregate_candidate,parent_weighted_dual_gate
from .data_guard import canonical_hash
from .followup_study import evaluate,learning_cases,stats,BASE_PROMPT,LIMITS
from .meta_agent import write_json,MetaResponseError
from .offline_replay import sandbox_counterfactual_report
from .policy_sandbox import InvalidCandidate,call_meta_policy,run_policy
from .run_qwen_rsi_study import parse_task_candidate,append_journal
from .schemas import TaskPolicy,RolloutRecord


def inspect(parent,raw,final,tasks,policy,working):
    paired=build_paired_deltas(parent,final)
    agg=aggregate_candidate(policy.policy_id,paired).to_dict()
    gate=parent_weighted_dual_gate(paired,12)
    cf=sandbox_counterfactual_report(raw,tasks,policy.post_rules_code,[g.task_id for g in gate],paired)
    domain={d:sum(r.em for r in parent if r.domain==d)/sum(r.domain==d for r in parent) for d in LIMITS}
    veto=any(e['implicated_rules'] for e in cf['evidence'])
    reasons=[]
    if agg['regressions']>working['r_max']:reasons.append('regression_limit')
    if agg['improvements']<=agg['regressions']:reasons.append('nonpositive_net_gain')
    if agg['worst_domain_em']+1e-12<min(domain.values())-working['domain_drop_tolerance']:reasons.append('worst_domain_drop')
    if veto:reasons.append('causal_veto')
    # Do not inherit the legacy OR(regressions>0) or any-domain-negative veto.
    cf['legacy_blocked']=cf['blocked']
    cf['blocked']=bool(reasons)
    return {'aggregation':agg,'gate':[{'task_id':g.task_id,'reason':g.reason,'risk_score':g.risk_score} for g in gate],
            'counterfactual':cf,'bounded_risk':{'accepted':not reasons,'reasons':reasons,
                'working_point':working,'parent_domain_em':domain,'causal_veto':veto}}


def feedback(entry):
    report=entry.get('report',{})
    cf=report.get('counterfactual')
    if cf:
        # Preserve every measured slice, outcome and entropy statistic without
        # repeating long draft strings at every later round/checkpoint.
        cf={**{k:v for k,v in cf.items() if k!='evidence'},'evidence':[
            {**{k:e[k] for k in ['task_id','raw_em','full_em','parent_em','parent_entropy',
                                 'candidate_entropy','delta_entropy','pred_changed','implicated_rules']},
             'rule_leave_one_out':{rid:{k:v for k,v in value.items() if k!='output'}
                                  for rid,value in e['rule_leave_one_out'].items()}}
            for e in cf['evidence']]}
    return {'policy_id':entry['policy_id'],'status':entry['status'],
            'aggregation':report.get('aggregation'),'bounded_risk':report.get('bounded_risk'),
            'gate':report.get('gate'), 'counterfactual':cf,
            'error_type':entry.get('error_type')}


def fit_history(build,history,limit):
    """Keep the original prompt when it fits. Never discard a measured case."""
    messages=build(history)
    if len(json.dumps(messages,ensure_ascii=False))<=limit:
        return messages
    compact=json.loads(json.dumps(history))
    for item in compact:
        cf=item.get('counterfactual') or {}
        for row in cf.get('evidence',[]):
            for observation in row['rule_leave_one_out'].values():
                observation.pop('disabled_output',None)
    messages=build(compact)
    if len(json.dumps(messages,ensure_ascii=False))<=limit:
        return messages
    # Store repeated field names once per table, preserving order and values.
    for item in compact:
        cf=item.get('counterfactual') or {}
        for container,key in [(cf,'evidence'),(item,'gate')]:
            rows=container.get(key)
            if rows:
                columns=list(rows[0])
                if all(set(row)==set(columns) for row in rows):
                    container[key]={'columns':columns,'rows':[[row[k] for k in columns] for row in rows]}
    return build(compact)


def proposal_messages(client,code,parent,cases,history):
    return fit_history(lambda h:call_meta_policy(code,'build_proposal_messages',parent.to_dict(),cases,h),
                       history,client.input_char_limit)


def propose(client,messages,purpose,parent,meta_id,out):
    entry={'policy_id':purpose,'parent_id':parent.policy_id,'meta_snapshot_id':meta_id,
           'purpose':purpose,'status':'invalid','adopted':False}
    try:
        obj=client.request(messages,purpose)
        write_json(out/(purpose+'.model_unmodified.json'),obj)
        policy=parse_task_candidate(obj,purpose,parent.policy_id,meta_id)
        entry.update(policy=policy.to_dict(),status='valid',model_json_sha256=canonical_hash(obj))
        return policy,entry
    except (MetaResponseError,InvalidCandidate) as exc:
        entry['error_type']=type(exc).__name__
        return None,entry
    finally:write_json(out/(purpose+'.entry.json'),entry)


def task_round(client,runner,parent,parent_dev,tasks,meta_code,cases,history,out,prefix,working,meta_id):
    out.mkdir(parents=True,exist_ok=True)
    pool=[]
    messages=proposal_messages(client,meta_code,parent,cases,history)
    candidate,entry=propose(client,messages,prefix+'_proposal',parent,meta_id,out)
    pool.append(entry)
    if candidate is None:return parent,parent_dev,pool
    for attempt in range(2):
        try:
            raw,final=evaluate(runner,tasks,candidate)
            report=inspect(parent_dev,raw,final,tasks,candidate,working)
            entry.update(report=report,rollouts=[r.to_dict() for r in final],
                         raw_rollouts=[r.to_dict() for r in raw],adopted=report['bounded_risk']['accepted'])
            entry['status']='adopted' if entry['adopted'] else 'rejected'
            append_journal(out/'RSI_ITERATIONS.md','Bounded Task decision',parent,candidate,report)
            write_json(out/'candidates_pool.json',pool)
            if entry['adopted']:return candidate,final,pool
            if attempt==0:
                repair=call_meta_policy(meta_code,'build_repair_messages',parent.to_dict(),candidate.to_dict(),report['counterfactual'])
                candidate,entry=propose(client,repair,prefix+'_repair',parent,meta_id,out)
                pool.append(entry)
                if candidate is None:break
        except InvalidCandidate as exc:
            entry.update(status='invalid',error_type=type(exc).__name__)
            break
    write_json(out/'candidates_pool.json',pool)
    return parent,parent_dev,pool


def shadow(client,runner,parent,old_code,pools,history,out,prefix,working,seed,checkpoint):
    out.mkdir(parents=True,exist_ok=True)
    result={'attempted':True,'promoted':False,'checkpoint':prefix,'opportunities_per_meta':1}
    system={'role':'system','content':
        'Return only strict JSON with exactly meta_policy_code (complete Python source) and change_reason. '
        'Improve Meta learning-case selection, proposal and repair instructions using the actual feedback. '
        'Preserve select_learning_cases(train_records,max_cases=12), build_proposal_messages(parent_policy,selected_cases,feedback_history), '
        'build_repair_messages(parent_policy,candidate_policy,counterfactual_report). Pure re/string/math imports only; '
        'no files/network/reflection/classes/decorators/lambdas. Do not change Task JSON schema or AUDIT_RULES contracts.'}
    messages=fit_history(lambda h:[system,{'role':'user','content':json.dumps(
        {'current_meta_policy':old_code,'feedback':h},ensure_ascii=False)}],history,client.input_char_limit)
    effective=old_code
    try:
        obj=client.request(messages,prefix+'_meta_self')
        write_json(out/'meta_candidate_unmodified.json',obj)
        if set(obj)!={'meta_policy_code','change_reason'} or not isinstance(obj['meta_policy_code'],str):raise InvalidCandidate('Meta schema')
        new_code=obj['meta_policy_code']
        (out/'meta_candidate.py').write_text(new_code)
        run_policy(new_code,kind='meta')
        train,dev=pools['train_meta_probe'],pools['dev_meta_probe']
        _,train_base=evaluate(runner,train,parent)
        _,dev_base=evaluate(runner,dev,parent)
        branches={}
        for label,code in [('old',old_code),('new',new_code)]:
            cases=learning_cases(code,train_base,train,seed,checkpoint)
            request=proposal_messages(client,code,parent,cases,history)
            policy,entry=propose(client,request,prefix+'_shadow_'+label,parent,'meta_'+label,out)
            records=dev_base
            effective_policy=parent
            if policy is not None:
                try:
                    raw,proposed=evaluate(runner,dev,policy)
                    report=inspect(dev_base,raw,proposed,dev,policy,working)
                    entry.update(report=report,rollouts=[r.to_dict() for r in proposed],status='shadow_evaluated')
                    if report['bounded_risk']['accepted']:
                        records=proposed
                        effective_policy=policy
                except InvalidCandidate as exc:entry.update(status='invalid',error_type=type(exc).__name__)
            branches[label]={'entry':entry,'records':records,'effective_policy':effective_policy}
        paired=build_paired_deltas(branches['old']['records'],branches['new']['records'])
        comparison=aggregate_candidate(prefix,paired).to_dict()
        old_worst=stats(branches['old']['records'])['worst_domain_em']
        objective=(comparison['improvements']-comparison['regressions'])/len(dev)-working['beta']*comparison['cvar_delta_entropy']
        valid=all(b['entry']['status']=='shadow_evaluated' for b in branches.values())
        new_raw,new_records=evaluate(runner,dev,branches['new']['effective_policy'])
        direct=inspect(branches['old']['records'],new_raw,new_records,dev,branches['new']['effective_policy'],working)
        promoted=valid and direct['bounded_risk']['accepted'] and objective>0
        result.update(promoted=promoted,comparison=comparison,risk_objective_new_minus_old=objective,
                      valid_shadow_pair=valid,old_worst_domain_em=old_worst,
                      comparison_bounded_risk=direct['bounded_risk'],
                      branches={k:v['entry'] for k,v in branches.items()})
        if promoted:effective=new_code
    except (MetaResponseError,InvalidCandidate) as exc:result['error_type']=type(exc).__name__
    write_json(out/'meta_self_update.json',result)
    (out/'meta_policy_next.py').write_text(effective)
    return effective,result


def run_seed(client,runner,pools,seed,out,working):
    out.mkdir(parents=True,exist_ok=True)
    seed_code=Path(__file__).with_name('seed_meta_policy.py').read_text()
    base=TaskPolicy('seed_task',None,BASE_PROMPT,'AUDIT_RULES = []\n','meta_seed','frozen baseline',[],[])
    train_tasks,dev_tasks=pools['train_task'],pools['dev_task']
    _,base_dev=evaluate(runner,dev_tasks,base)
    write_json(out/'baseline_dev.json',[r.to_dict() for r in base_dev])
    pool=[]
    policies={base.policy_id:base.to_dict()}
    current,current_dev,history=base,base_dev,[]

    def round_once(policy,dev,code,feedback_history,branch,round_id):
        folder=out/branch/f'round_{round_id}'
        marker=folder/'round_complete.json'
        identity={'seed':seed,'round':round_id,'branch':branch,'parent_sha256':canonical_hash(policy.to_dict()),
                  'meta_sha256':hashlib.sha256(code.encode()).hexdigest(),'working_point':working}
        if marker.exists():
            saved=json.loads(marker.read_text())
            if saved['identity']!=identity:raise ValueError('Round recovery identity differs')
            return TaskPolicy(**saved['policy']),[RolloutRecord(**r) for r in saved['dev']],saved['pool']
        _,train=evaluate(runner,train_tasks,policy)
        cases=learning_cases(code,train,train_tasks,seed,round_id)
        active,records,entries=task_round(client,runner,policy,dev,dev_tasks,code,cases,feedback_history,folder,
            f's{seed}_{branch}_r{round_id}',working,branch+':'+identity['meta_sha256'])
        write_json(marker,{'identity':identity,'policy':active.to_dict(),'dev':[r.to_dict() for r in records],'pool':entries})
        return active,records,entries

    def collect(entries,history):
        pool.extend(entries)
        history.extend(feedback(e) for e in entries)
        for e in entries:
            if e.get('policy'):policies[e['policy_id']]=e['policy']
        write_json(out/'candidates_pool.json',pool)

    for round_id in (1,2):
        current,current_dev,entries=round_once(current,current_dev,seed_code,history,'shared',round_id)
        collect(entries,history)
    branches={}
    checkpoints=[]
    for branch in ('fixed','self'):
        policy,dev,code,branch_history=current,current_dev,seed_code,list(history)
        for round_id in range(3,9):
            previous=round_id-1
            if branch=='self' and previous in (2,4,6):
                folder=out/'self'/f'meta_after_{previous}'
                marker=folder/'checkpoint_complete.json'
                identity={'parent_sha256':canonical_hash(policy.to_dict()),'meta_sha256':hashlib.sha256(code.encode()).hexdigest(),
                          'seed':seed,'checkpoint':previous,'working_point':working}
                if marker.exists():
                    saved=json.loads(marker.read_text())
                    if saved['identity']!=identity:raise ValueError('Checkpoint recovery differs')
                    code=saved['effective_code'];result=saved['result']
                else:
                    code,result=shadow(client,runner,policy,code,pools,branch_history,folder,
                        f's{seed}_checkpoint_{previous}',working,seed,previous)
                    write_json(marker,{'identity':identity,'effective_code':code,'result':result})
                checkpoints.append(result)
                branch_history.append({'meta_checkpoint':previous,'promoted':result['promoted'],
                                       'comparison':result.get('comparison'),'error_type':result.get('error_type')})
            policy,dev,entries=round_once(policy,dev,code,branch_history,branch,round_id)
            collect(entries,branch_history)
            write_json(out/'live_progress.json',{'seed':seed,'branch':branch,'round':round_id,
                       'active_policy':policy.policy_id,'dev_stats':stats(dev,base_dev),'time':time.time()})
        branches[branch]=policy
    options=[]
    for entry in pool:
        if not entry.get('rollouts') or not entry.get('raw_rollouts'):continue
        policy=TaskPolicy(**entry['policy'])
        raw=[RolloutRecord(**r) for r in entry['raw_rollouts']]
        final=[RolloutRecord(**r) for r in entry['rollouts']]
        report=inspect(base_dev,raw,final,dev_tasks,policy,working)
        options.append((policy.policy_id,report))
    base_report=aggregate_candidate(base.policy_id,build_paired_deltas(base_dev,base_dev)).to_dict()
    def choose(field,bounded=False):
        eligible=[(pid,r['aggregation']) for pid,r in options if not bounded or r['bounded_risk']['accepted']]
        if not bounded:eligible.append((base.policy_id,base_report))
        return min(eligible,key=lambda x:(-x[1][field],x[1]['regressions'],-x[1]['improvements'],x[0]))[0] if eligible else base.policy_id
    selected={'B0':base.policy_id,'B1':choose('b1_mean_score'),'B2':choose('b2_neg_mean_entropy'),
              'B3(bounded)':choose('b3_neg_cvar_delta_h',True),
              'M(fixed)':branches['fixed'].policy_id,'M(self)':branches['self'].policy_id}
    result={'seed':seed,'selected':selected,'task_rounds_per_branch':8,'shared_initial_rounds':2,
            'meta_checkpoints':checkpoints,'meta_promotions':sum(r['promoted'] for r in checkpoints),
            'pool_id_sha256':canonical_hash({p:sorted(t.task_id for t in ts) for p,ts in pools.items()}),
            'candidate_attempts':len(pool),'valid_candidates':len(options),'final_read':False}
    write_json(out/'policies.json',policies)
    write_json(out/'selection.before-final.json',result)
    return result,policies
