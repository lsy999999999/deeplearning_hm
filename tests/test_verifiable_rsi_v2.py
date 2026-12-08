import pytest

from research.verifiable_rsi_v2.aggregators import (
    aggregate_candidate,
    build_paired_deltas,
    dual_signal_gate,
    evaluate_gate_vs_random,
)
from research.verifiable_rsi_v2.offline_replay import OfflineReplaySimulator, ReplayRule
from research.verifiable_rsi_v2.schemas import RolloutRecord
from research.verifiable_rsi_v2.scoring import score_prediction


def _rec(tid, domain, pred, gold, em, h):
    return RolloutRecord(
        task_id=tid,
        domain=domain,
        subtask="test",
        policy_id="p",
        model_id="mock",
        raw_output=pred,
        extracted_answer=pred,
        gold_answer=gold,
        em=em,
        f1=em,
        mean_entropy=h,
        answer_span_entropy=h,
        max_entropy=h,
        first_token_entropy=h,
        num_tokens=4,
        latency_sec=0.1,
    )


def test_scoring_qa_and_gsm8k():
    em, f1, _ = score_prediction("hotpotqa", "Final Answer: The Graham County, Kansas.", "Graham County, Kansas")
    assert em == 1.0 and f1 == 1.0
    em_m, _, ext = score_prediction("gsm8k", "Step 1: 4*3+5*2-4 = 18\nFinal Answer: $18.00", "#### 18")
    assert em_m == 1.0 and ext == "18"


def test_confident_wrongness_and_dual_signal_gate():
    parents = [
        _rec("t1", "hotpotqa", "A and B", "A and B", 1.0, 0.010),   # will become confident wrongness!
        _rec("t2", "hotpotqa", "X, Y", "X, Y", 1.0, 0.005),         # will become silent entropy spike!
        _rec("t3", "gsm8k", "42", "42", 1.0, 0.020),                # unchanged
        _rec("t4", "gsm8k", "9", "9", 1.0, 0.020),                  # unchanged
        _rec("t5", "twowiki", "Foo", "Foo", 1.0, 0.015),            # unchanged
    ]
    cands = [
        _rec("t1", "hotpotqa", "A", "A and B", 0.0, 0.001),         # lower entropy, regressed!
        _rec("t2", "hotpotqa", "X, Y", "X, Y", 1.0, 0.250),         # still right, entropy spiked 50x!
        _rec("t3", "gsm8k", "42", "42", 1.0, 0.020),
        _rec("t4", "gsm8k", "9", "9", 1.0, 0.020),
        _rec("t5", "twowiki", "Foo", "Foo", 1.0, 0.015),
    ]
    deltas = build_paired_deltas(parents, cands)
    agg = aggregate_candidate("cand_bad", deltas, spike_threshold=0.05)
    assert agg.regressions == 1
    assert agg.confident_wrongness_count == 1
    assert agg.silent_entropy_spike_count == 1
    assert agg.worst_domain_em == 0.5

    # DualSignalGate (label-free!) should immediately catch t1 (confident disagreement) & t2 (spike)
    gated = dual_signal_gate(deltas, budget_k=2, spike_threshold=0.05)
    gated_ids = [g.task_id for g in gated]
    assert "t1" in gated_ids
    assert "t2" in gated_ids

    cmp = evaluate_gate_vs_random(deltas, budget_k=2, spike_threshold=0.05, random_trials=100)
    assert cmp["dual_gate_recall"] == 1.0
    assert cmp["dual_gate_recall"] > cmp["random_mean_recall"]


def test_offline_replay_counterfactual_attribution():
    parents = [_rec("q1", "hotpotqa", "Uhm Jung-hwa and Song Seung-heon", "Uhm Jung-hwa and Song Seung-heon", 1.0, 0.001)]
    lookup = {"q1": ("Who stars in the movie?", "Stars Uhm Jung-hwa and Song Seung-heon.")}
    sim = OfflineReplaySimulator(parents, lookup)

    rules = [
        ReplayRule("strip_prefix", lambda a, q, c: a.removeprefix("Answer: ").strip()),
        ReplayRule("first_person_only", lambda a, q, c: a.split(" and ")[0] if q.lower().startswith("who") else a),
    ]
    outcomes = sim.counterfactually_verify(["q1"], rules)
    assert len(outcomes) == 1
    o = outcomes[0]
    assert o.baseline_em == 1.0
    assert o.full_candidate_em == 0.0
    assert o.implicated_rules == ["first_person_only"]
