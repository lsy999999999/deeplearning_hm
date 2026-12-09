"""Meaningful isolation, recovery, accounting and reconstructed-veto tests; zero API."""
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.mechanism_suite_v2.build_suite import build,validate
from research.mechanism_suite_v2.experiment import observations,intervention,MechanismClient,run_one
from research.verifiable_rsi_v2.meta_agent import MetaResponseError,BudgetExceededError
from scripts.run_followup_log_ablations import acceptance


def test_constructed_labels_and_family_isolation():
    suite=build();assert json.loads(json.dumps(suite))==suite; audit=validate(suite)
    assert audit['unique_inputs']==288 and audit['split_inputs']=={'train':96,'dev':48,'test':144}
    split=audit['family_splits'];assert not(set(split['train'])&set(split['test']))
    assert {'compound_negation','cross_sentence_reference'}<=set(split['test'])


def test_a4_trace_removed_and_hidden_inputs_never_visible():
    unit=next(u for u in build()['units'] if u['family']=='cross_sentence_reference')
    full=observations(unit,'Full');no_trace=observations(unit,'A4_no_trace')
    assert 'execution_trace' in full and 'execution_trace' not in no_trace
    assert {k:v for k,v in full.items() if k!='execution_trace'}==no_trace
    for r in unit['rows'][3:]:assert r['context'] not in json.dumps(full)
    assert not({'family','condition','reference_implicated_rules','gold','visibility'}&set(full))


def test_a3_executes_no_intervention(monkeypatch):
    import research.mechanism_suite_v2.experiment as m
    def fail(*args,**kwargs):raise AssertionError('Forbidden intervention executed')
    monkeypatch.setattr(m,'apply',fail)
    assert intervention({},'A3_no_intervention',{'intervene_rule_ids':['r86']})['available'] is False


def test_client_recovery_no_repeat_and_local_cap(tmp_path):
    seen=[]
    def fake(req):
        seen.append(req);return {'choices':[{'finish_reason':'stop','message':{'content':'{"ok":true}'}}],'usage':{'prompt_tokens':1,'completion_tokens':1}}
    c=MechanismClient(tmp_path/'run/api',tmp_path,'dev',fake);messages=[{'role':'user','content':'hello'}]
    assert c.request(messages,'one')=={'ok':True};assert c.request(messages,'one')=={'ok':True};assert len(seen)==1
    c.request(messages,'two')
    with pytest.raises(BudgetExceededError):c.request(messages,'three')
    assert len(seen)==2 and len(json.loads((tmp_path/'global_budget.json').read_text())['attempts'])==2


def test_client_failed_request_never_retries(tmp_path):
    seen=[]
    def fake(req):seen.append(req);raise RuntimeError('no transport')
    c=MechanismClient(tmp_path/'run/api',tmp_path,'dev',fake);messages=[{'role':'user','content':'hello'}]
    for _ in range(2):
        with pytest.raises(MetaResponseError):c.request(messages,'one')
    assert len(seen)==1


def test_gate_off_reconstructs_veto_not_overwritten_blocked():
    report={'aggregation':{'regressions':2,'improvements':3},'counterfactual':{'blocked':True,
        'domain_em_changes':{'qa':0.1},'evidence':[{'implicated_rules':[]}]}}
    assert not acceptance(report) and acceptance(report,True)
    report['counterfactual']['evidence'][0]['implicated_rules']=['cause']
    assert not acceptance(report,True)


def test_two_calls_unmodified_patch_and_hidden_scoring(tmp_path):
    unit=next(u for u in build()['units'] if u['condition']=='beneficial');count=[]
    def fake(req):
        count.append(req)
        value={'harmful':False,'suspected_rule_ids':[],'intervene_rule_ids':[],'reason':'keep improvement'} if len(count)==1 else {'action':'keep','post_rules_code':'','reason':'keep'}
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}],'usage':{'prompt_tokens':1,'completion_tokens':1}}
    result=run_one(unit,'Full',0,'dev',tmp_path,fake)
    assert len(count)==2 and result['hidden_repaired_correct']==3 and not result['errors']
    assert result['beneficial_correct_retained']==3
    result2=run_one(unit,'Full',0,'dev',tmp_path,fake);assert result2==result and len(count)==2


def test_global_phase_cap_blocks_dispatch(tmp_path):
    state={'caps':{'dev':48,'test':432},'attempts':[{'phase':'dev'} for _ in range(48)]}
    (tmp_path/'global_budget.json').write_text(json.dumps(state));seen=[]
    def fake(req):seen.append(req);raise AssertionError('Should not dispatch')
    c=MechanismClient(tmp_path/'new/api',tmp_path,'dev',fake)
    with pytest.raises(BudgetExceededError):c.request([{'role':'user','content':'hello'}],'new')
    assert not seen and len(json.loads((tmp_path/'global_budget.json').read_text())['attempts'])==48
