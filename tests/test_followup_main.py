from pathlib import Path
import json
import pytest

from research.verifiable_rsi_v2.followup_study import (
    CachedRunner, RecoverableClient, final_evaluation, freeze, evaluate)
from research.verifiable_rsi_v2.schemas import RolloutRecord, TaskExample, TaskPolicy


def test_recovery_never_dispatches_an_already_paid_request(tmp_path):
    sent = []
    def transport(request):
        sent.append(request)
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}]}
    messages = [{'role': 'user', 'content': 'test'}]
    c = RecoverableClient(tmp_path, 1, transport=transport)
    assert c.request(messages, 'unique') == {'ok': True}
    restarted = RecoverableClient(tmp_path, 1, transport=transport)
    assert restarted.request(messages, 'unique') == {'ok': True}
    assert len(sent) == 1
    with pytest.raises(RuntimeError, match='differs'):
        restarted.request([{'role': 'user', 'content': 'changed'}], 'unique')


def test_pure_post_rule_candidate_reuses_raw_logits_and_cache_has_no_labels(tmp_path):
    calls = []
    class Fake:
        def run_batch(self, tasks, prompt, pid, **kwargs):
            calls.append(kwargs)
            return [RolloutRecord(t.task_id, t.domain, t.subtask, pid, 'fake',
                    'Final Answer: Alice and Bob', 'alice and bob', t.gold_answer,
                    1, 1, .1, .1, .1, .1, 5, .001) for t in tasks]
    runner = CachedRunner.__new__(CachedRunner)
    runner.raw_runner, runner.cache, runner.batch_size, runner.model_hash = Fake(), tmp_path, 4, 'frozen'
    task = TaskExample('x', 'hotpotqa', 'bridge', 'Who?', 'ctx', 'Alice and Bob')
    a = TaskPolicy('a', None, 'same', 'AUDIT_RULES=[]', 'm', 'test', [], [])
    b = TaskPolicy('b', 'a', 'same', "def cut(a,q,c):\n return a.split(' and ')[0]\nAUDIT_RULES=[('cut',cut)]", 'm', 'test', [], [])
    _, ra = evaluate(runner, [task], a)
    _, rb = evaluate(runner, [task], b)
    assert len(calls) == 1
    assert ra[0].em == 1 and rb[0].em == 0
    assert ra[0].answer_span_entropy == rb[0].answer_span_entropy
    cached = json.loads(next(tmp_path.glob('*.json')).read_text())
    assert cached['gold_answer'] == '' and cached['em'] == 0


def test_final_answers_cannot_open_before_all_method_selections(tmp_path):
    with pytest.raises(ValueError, match='three seeded'):
        final_evaluation(None, {}, tmp_path/'missing', tmp_path, {}, {})
    assert not (tmp_path/'final_open_receipt.json').exists()


def test_freeze_json_roundtrip_and_changed_selection_rejected(tmp_path):
    p = tmp_path/'freeze.json'
    freeze(p, {'seeds': (43, 44, 45)})
    freeze(p, {'seeds': (43, 44, 45)})
    with pytest.raises(RuntimeError, match='Frozen value changed'):
        freeze(p, {'seeds': (43, 44)})
