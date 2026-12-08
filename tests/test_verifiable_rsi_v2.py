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

from dataclasses import replace
import json
from pathlib import Path

from research.verifiable_rsi_v2.aggregators import parent_weighted_dual_gate, evaluate_gate_ablation
from research.verifiable_rsi_v2.data_guard import GROUPS, POOLS, validate_pool_contract, freeze_selection, read_final_gold
from research.verifiable_rsi_v2.meta_agent import MatpoolMetaClient, BudgetExceededError, MetaResponseError
from research.verifiable_rsi_v2.policy_sandbox import apply_post_rules, run_policy, InvalidCandidate, call_meta_policy
from research.verifiable_rsi_v2.run_qwen_rsi_study import parse_task_candidate, adoption_allowed, run_task_round
from research.verifiable_rsi_v2.schemas import TaskExample, TaskPolicy
from research.verifiable_rsi_v2.offline_replay import sandbox_counterfactual_report


def _delta(h=0.01, dh=-0.001, changed=True):
    p = _rec("t", "hotpotqa", "alpha beta", "alpha beta", 1, h)
    c = _rec("t", "hotpotqa", "alpha" if changed else "alpha beta", "alpha beta", 0 if changed else 1, h + dh)
    return build_paired_deltas([p], [c])[0]


@pytest.mark.parametrize("changed,dh,score", [(True, .1, 1.7), (True, -.1, 1.3),
                                               (True, .02, 1.02), (False, .1, .1)])
def test_weighted_gate_formula(changed, dh, score):
    d = _delta(.2, dh, changed)
    assert parent_weighted_dual_gate([d], 1)[0].risk_score == pytest.approx(score / .25)


def test_weighted_gate_is_label_free_and_protects_confident_parent():
    confident = _delta(.001, -.0001)
    noisy = replace(_delta(4, 3), task_id="noise", parent_em=0, cand_em=0)
    assert parent_weighted_dual_gate([noisy, confident], 1)[0].task_id == "t"
    relabelled = [replace(d, parent_em=1-d.parent_em, cand_em=1-d.cand_em,
                         gold_answer="secret-changed") for d in (noisy, confident)]
    assert [g.task_id for g in parent_weighted_dual_gate(relabelled, 2)] == ["t", "noise"]
    assert parent_weighted_dual_gate([confident], 0) == []
    with pytest.raises(ValueError):
        parent_weighted_dual_gate([confident], -1)


def test_ablation_variants_and_matched_random():
    ds = [_delta(), replace(_delta(.1, .2), task_id="spike")]
    result = evaluate_gate_ablation(ds, 1, random_trials=20)
    assert set(result) >= {"parent_weighted_dual", "spike_only", "confident_disagreement_only",
                           "v1_unweighted_dual", "random"}
    assert result["spike_only"]["selected_ids"] == ["spike"]
    assert result["confident_disagreement_only"]["selected_ids"] == ["t"]
    assert result["random"]["selected"] == 1
    assert result == evaluate_gate_ablation(ds, 1, random_trials=20)


@pytest.mark.parametrize("code", ["import os\nAUDIT_RULES = []", "AUDIT_RULES = open('x')",
    "def f(a,q,c):\n return a.__class__\nAUDIT_RULES=[('x',f)]",
    "def f(a,q,c):\n return getattr(a, 'upper')()\nAUDIT_RULES=[('x',f)]",
    "import re\nAUDIT_RULES=[('x',re.compile('a'))]",
    "def f(a,q,c):\n return a\nAUDIT_RULES=[('x',f)]*5"])
def test_sandbox_rejects_unsafe_or_malformed_rules(code):
    with pytest.raises(InvalidCandidate):
        apply_post_rules(code, [])


def test_sandbox_pure_rule_and_timeout():
    code = 'import re\ndef clean(answer: str, question: str, context: str) -> str:\n return re.sub("^Answer: ", "", answer)\nAUDIT_RULES = [("clean", clean)]'
    rows = [{"answer": "Answer: London", "question": "where?", "context": "London"}]
    assert apply_post_rules(code, rows)["outputs"] == ["London"]
    assert apply_post_rules(code, rows, ["clean"])["outputs"] == ["Answer: London"]
    code = "def hang(a,q,c):\n while True:\n  pass\nAUDIT_RULES=[('hang',hang)]"
    with pytest.raises(InvalidCandidate):
        run_policy(code, rows=rows, timeout=.15)


def _groups():
    return {g: {p: [] if p == "final" else [p + "_id"] for p in POOLS} for g in GROUPS}


def test_identical_pools_independent_of_meta_self_update():
    groups = _groups()
    result = validate_pool_contract(groups)
    assert len(set(result["pool_id_sha256"].values())) == 1
    groups["M(fixed)"]["train_task"] = ["different"]
    with pytest.raises(ValueError):
        validate_pool_contract(groups)


def test_pool_overlap_and_exposure_rejected():
    groups = _groups()
    for g in groups.values():
        g["final"] = ["exposed"]
    with pytest.raises(ValueError):
        validate_pool_contract(groups, ["exposed"])
    for g in groups.values():
        g["final"] = g["dev_task"][:]
    with pytest.raises(ValueError):
        validate_pool_contract(groups)


def test_final_answers_only_after_all_group_selections_frozen(tmp_path):
    seal = tmp_path / "gold.json"
    seal.write_text('{"final": "hidden answer"}')
    selection = tmp_path / "selection.before-final.json"
    with pytest.raises(FileNotFoundError):
        read_final_gold(seal, selection, "missing")
    sha = freeze_selection(selection, {g: "parent" for g in GROUPS}, {g: "hash" for g in GROUPS})
    assert read_final_gold(seal, selection, sha)["final"] == "hidden answer"
    with pytest.raises(FileExistsError):
        freeze_selection(selection, {}, {})


def _response(obj, finish="stop"):
    return {"id": "receipt", "model": "deepseek-flash", "usage": {"prompt_tokens": 13,
            "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 2}},
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps(obj)}}]}


def test_api_hard_cap_is_durable_and_logs_fixed_parameters(tmp_path, monkeypatch):
    monkeypatch.setenv("MATPOOL_API_KEY", "test-secret-only")
    requests = []
    def transport(request):
        requests.append(request)
        return _response({"reason": "test-secret-only"})
    client = MatpoolMetaClient(tmp_path, max_api_calls=1, transport=transport)
    assert client.request([{"role": "user", "content": "test"}], "first")["reason"] == "test-secret-only"
    other = MatpoolMetaClient(tmp_path, max_api_calls=6, transport=transport)
    with pytest.raises(BudgetExceededError):
        other.request([{"role": "user", "content": "test"}], "second")
    assert len(requests) == 1
    assert requests[0]["temperature"] == 0 and requests[0]["max_tokens"] == 3000
    assert requests[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "test-secret-only" not in "".join(p.read_text() for p in tmp_path.rglob("*.json"))
    receipt = client.write_usage_summary()
    assert receipt["actual_api_calls"] == 1 and receipt["prompt_tokens"] == 13
    assert receipt["cached_tokens"] == 2


def test_invalid_json_counts_once_no_retries(tmp_path):
    calls = []
    def broken(request):
        calls.append(1)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "```json\n{}\n```"}}]}
    client = MatpoolMetaClient(tmp_path, 1, transport=broken)
    with pytest.raises(MetaResponseError):
        client.request([{"role": "user", "content": "test"}], "bad_json")
    assert len(calls) == 1 and client.write_usage_summary()["actual_api_calls"] == 1


def test_input_cap_precedes_dispatch(tmp_path):
    client = MatpoolMetaClient(tmp_path, transport=lambda r: pytest.fail("No request allowed"))
    with pytest.raises(MetaResponseError):
        client.request([{"role": "user", "content": "x" * 60001}], "oversized")
    assert client.write_usage_summary()["actual_api_calls"] == 0


def test_exact_draft_replay_attributes_only_rule_harm():
    p = _rec("t", "hotpotqa", "Final Answer: Alice and Bob", "Alice and Bob", 1, .01)
    p.extracted_answer = "alice and bob"
    c = replace(p, extracted_answer="alice", em=0, f1=.5)
    task = TaskExample("t", "hotpotqa", "test", "Who?", "Alice and Bob", "Alice and Bob")
    code = "def first(answer, question, context):\n return answer.split(' and ')[0]\nAUDIT_RULES=[('first',first)]"
    report = sandbox_counterfactual_report([p], [task], code, ["t"], build_paired_deltas([p], [c]))
    assert report["blocked"] and report["evidence"][0]["implicated_rules"] == ["first"]
    assert report["evidence"][0]["raw_draft"].startswith("Final Answer:")
    assert report["api_calls"] == report["gpu_calls"] == 0


def test_one_directed_repair_then_rejects_without_retry(tmp_path):
    from research.verifiable_rsi_v2.run_qwen_rsi_study import BASE_PROMPT
    meta_code = Path(__file__).parents[1].joinpath("research/verifiable_rsi_v2/seed_meta_policy.py").read_text()
    parent = TaskPolicy("parent", None, BASE_PROMPT, "AUDIT_RULES=[]", "meta_seed", "seed", [], [])
    task = TaskExample("t", "hotpotqa", "test", "Who?", "Alice and Bob", "Alice and Bob")
    record = _rec("t", "hotpotqa", "Final Answer: Alice and Bob", "Alice and Bob", 1, .01)
    record.extracted_answer = "alice and bob"
    bad = {"system_prompt": "same", "post_rules_code": "def cut(a,q,c):\n return a.split(' and ')[0]\nAUDIT_RULES=[('cut',cut)]",
           "change_reason": "model reason", "expected_improvements": [], "expected_invariants": []}
    client = MatpoolMetaClient(tmp_path / "api", 2, transport=lambda r: _response(bad))
    class Runner:
        def run_batch(self, tasks, prompt, pid, **kwargs):
            return [replace(record, policy_id=pid)]
    pool = []
    final, _, _ = run_task_round(client, Runner(), parent, [record], [task], meta_code,
                                  [], [], pool, tmp_path, 1)
    assert final.policy_id == "parent"
    assert len(pool) == 2 and not any(e["adopted"] for e in pool)
    assert pool[0]["status"] == "blocked" and pool[1]["status"] == "rejected"
    assert client.write_usage_summary()["actual_api_calls"] == 2
    assert pool[0]["model_json_unmodified"] == pool[1]["model_json_unmodified"] == bad


def test_meta_seed_executes_in_isolated_worker():
    source = Path(__file__).parents[1].joinpath("research/verifiable_rsi_v2/seed_meta_policy.py").read_text()
    cases = [{"em": 1, "answer_span_entropy": .1, "task_id": "good"},
             {"em": 0, "answer_span_entropy": .4, "task_id": "bad"}]
    assert call_meta_policy(source, "select_learning_cases", cases, 1)[0]["task_id"] == "bad"
    assert len(call_meta_policy(source, "build_proposal_messages", {}, [], [])) == 2


def test_multistop_batch_truncation_and_entropy():
    torch = pytest.importorskip("torch")
    from research.verifiable_rsi_v2.local_logits_runner import LocalLogitsTaskRunner
    assert LocalLogitsTaskRunner.effective_length([10, 11, 2, 0, 0], [2, 3], 0) == 2
    assert LocalLogitsTaskRunner.effective_length([3, 0], [2, 3], 0) == 0
    assert LocalLogitsTaskRunner.effective_length([7, 0, 8], [2, 3], 0) == 1
    hs = LocalLogitsTaskRunner.step_entropies([torch.tensor([[0., 0.], [0., -float('inf')]])])
    assert hs[0][0] == pytest.approx(.69314718)
    assert hs[1][0] == 0.0


def test_run_batch_uses_left_padding_width_and_per_row_first_stop():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from research.verifiable_rsi_v2.local_logits_runner import LocalLogitsTaskRunner
    class Inputs(dict):
        def to(self, device):
            return self
    class Tokenizer:
        pad_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]
        def encode(self, prompt):
            return [7, 8, 9]
        def __call__(self, prompts, padding, return_tensors, max_length):
            assert padding and len(prompts) == 2
            return Inputs(input_ids=torch.tensor([[0, 8, 9], [7, 8, 9]]),
                          attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]))
        def decode(self, ids, **kwargs):
            return " ".join(str(i) for i in ids)
    class Model:
        def generate(self, **kwargs):
            assert kwargs["eos_token_id"] == [2, 3] and kwargs["do_sample"] is False
            return SimpleNamespace(sequences=torch.tensor([[0, 8, 9, 6, 2, 0], [7, 8, 9, 5, 4, 3]]),
                                   scores=tuple(torch.zeros(2, 10) for _ in range(3)))
    runner = LocalLogitsTaskRunner.__new__(LocalLogitsTaskRunner)
    runner.device, runner.model_id = "cpu", "fake"
    runner.tokenizer, runner.model, runner.stop_token_ids = Tokenizer(), Model(), [2, 3]
    tasks = [TaskExample(str(i), "hotpotqa", "test", "q", "ctx", str(i)) for i in range(2)]
    records = runner.run_batch(tasks, "prompt", "policy", batch_size=4)
    assert [r.raw_output for r in records] == ["6", "5 4"]
    assert [r.num_tokens for r in records] == [1, 2]
    assert records[0].answer_span_entropy == pytest.approx(records[1].answer_span_entropy)
