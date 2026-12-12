import json
import sys

import pytest

from research.mechanism_suite_v2_hard import evidence as evidence_module
from research.mechanism_suite_v2_hard.validate_hard_suite import behavior, validate
from research.verifiable_rsi_v2.policy_sandbox import InvalidCandidate, apply_post_rules


def code(n):
    return '\n'.join(f'def f{i}(answer, question, context):\n    return answer' for i in range(n))+'\nAUDIT_RULES = ['+', '.join(f'("r{i}", f{i})' for i in range(n))+']\n'


@pytest.mark.skipif(sys.platform != 'linux', reason='Resource-limited worker requires Linux; run on server')
def test_legacy_cap_and_opt_in_hard_cap():
    source=code(6)
    with pytest.raises(InvalidCandidate):
        apply_post_rules(source,[])
    assert len(apply_post_rules(source,[],max_rules=6)['rule_ids'])==6
    with pytest.raises(InvalidCandidate):
        apply_post_rules(code(7),[],max_rules=6)
    with pytest.raises(InvalidCandidate):
        apply_post_rules(source,[],max_rules=100)


def test_hard_extension_retains_sandbox_security():
    for source in ['import os\nAUDIT_RULES=[]','x=open("/tmp/hidden")\nAUDIT_RULES=[]']:
        with pytest.raises(InvalidCandidate):
            apply_post_rules(source,[],max_rules=6)


def test_empty_or_legacy_suite_fails_before_requests():
    with pytest.raises(AssertionError):
        validate([],'.',set(),set())


def test_arm_boundary_never_exposes_hidden_or_oracle(monkeypatch):
    def fake_apply(source,rows,disabled=()):
        return {'rule_ids':['a','b','c','d','e'],'outputs':[r['draft'] for r in rows]}
    monkeypatch.setattr(evidence_module,'apply',fake_apply)
    visible={'visibility':'visible','draft':'VISIBLE','question':'question','context':'context','gold':'VISIBLE','domain':'hotpotqa'}
    hidden={**visible,'visibility':'hidden','draft':'SECRET_HIDDEN','gold':'SECRET_GOLD'}
    unit={'rows':[visible,hidden],'parent_code':'parent','candidate_code':'candidate',
          'oracle_conditional_repair':'SECRET_ORACLE','culprit_rule_ids':['SECRET_CULPRIT']}
    for arm in evidence_module.ARMS:
        e=evidence_module.evidence(unit,arm)
        text=json.dumps(e)
        assert 'SECRET' not in text
        assert ('execution_trace' in e)==(arm!='A4_no_trace')
        assert ('pair_interventions' in e)==(arm!='A3_no_intervention')
        assert ('single_rule_disabled' in e)==(arm!='A3_no_intervention')
        if arm!='A3_no_intervention':
            assert len(e['pair_interventions'])==10
            assert all(len(p['outcomes'])==4 for p in e['pair_interventions'])
