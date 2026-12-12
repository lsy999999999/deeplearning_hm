import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('v22_pareto', Path(__file__).parents[1]/'scripts/run_v22_pareto.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(pid='a', regressions=2, improvements=8, worst=.5, parent=.5, veto=False):
    return {'policy_id': pid, 'parent_worst_domain_em': parent, 'causal_veto': veto,
            'aggregation': {'regressions': regressions, 'improvements': improvements,
                            'worst_domain_em': worst, 'mean_em': .8,
                            'cvar_delta_entropy': .1, 'b1_mean_score': .8}}


def test_risk_boundary_and_domain_boundary():
    assert not MODULE.eligible(row(), 1, True)
    assert MODULE.eligible(row(), 2, True)
    assert MODULE.eligible(row(worst=.475), 2, True)
    assert not MODULE.eligible(row(worst=.4749), 2, True)
    assert MODULE.eligible(row(worst=.1), 2, False)


def test_unlimited_still_requires_net_gain():
    assert not MODULE.eligible(row(regressions=8, improvements=8), 'inf', False)
    assert not MODULE.eligible(row(regressions=8, improvements=7), 'inf', False)
    assert MODULE.eligible(row(regressions=8, improvements=9), 'inf', False)


def test_causal_veto_is_full_specific():
    assert MODULE.eligible(row(veto=True), 2, True)
    assert not MODULE.eligible(row(veto=True), 2, True, full=True)


def test_ties_do_not_depend_on_input_order():
    a, b = row('a'), row('b')
    for rows in ([b, a], [a, b]):
        assert MODULE.choose(rows, 'B1_MeanScore')['policy_id'] == 'a'
        assert MODULE.choose(rows, 'Full_RiskComposite_beta0.25')['policy_id'] == 'a'
    assert MODULE.choose([row('a', regressions=2), row('z', regressions=1)], 'B1_MeanScore')['policy_id']=='z'
    assert MODULE.choose([], 'B1_MeanScore') is None


def test_frozen_choice_cannot_change(tmp_path):
    path=tmp_path/'choice.json'
    MODULE.freeze(path, {'policy':'a'})
    MODULE.freeze(path, {'policy':'a'})
    with pytest.raises(ValueError, match='Frozen output differs'):
        MODULE.freeze(path, {'policy':'b'})


def test_replay_cannot_open_final_data(tmp_path,monkeypatch):
    source=tmp_path/'source'
    source.mkdir()
    (source/'COMPLETED.json').write_text('{}')
    (source/'final_gold_sealed.json').write_text('must never open this')
    policy={'system_prompt':'prompt','post_rules_code':'AUDIT_RULES=[]'}
    for seed in (43,44,45):
        folder=source/f'seed_{seed}'
        folder.mkdir()
        ds=[MODULE.PairedTaskDelta(task_id=f'{domain}:dev:{i}',domain=domain,subtask='test',
             parent_em=1.,cand_em=1.,parent_f1=1.,cand_f1=1.,parent_entropy=.1,cand_entropy=.1,
             delta_entropy=0.,pred_changed=False,parent_answer='a',cand_answer='a',gold_answer='a')
            for domain in ('gsm8k','hotpotqa','twowiki') for i in range(40)]
        agg=MODULE.aggregate_candidate('candidate',ds).to_dict()
        entry={'policy_id':'candidate','parent_id':'seed_task','policy':policy,'rollouts':[{}],
               'report':{'aggregation':agg,'counterfactual':{'blocked':True,'evidence':[]}}}
        (folder/'candidates_pool.json').write_text(json.dumps([entry]))
        (folder/'policies.json').write_text(json.dumps({'seed_task':policy}))
        (folder/'relative_seed_candidate.json').write_text(json.dumps([d.to_dict() for d in ds]))
    original=Path.read_bytes
    def guarded(path):
        if source in path.parents and 'final' in path.name:
            raise AssertionError('Final data opened during dev selection')
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',guarded)
    audit=MODULE.replay(source,tmp_path/'output')
    assert audit['selection_points']==336 and not audit['final_data_read']
