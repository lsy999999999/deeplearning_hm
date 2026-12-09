"""One-round, <=6 API smoke orchestrator with pre-adoption causal checks.

The reusable round/selection/Meta-shadow functions implement development-only
execution. The smoke CLI rejects final IDs and never opens sealed final gold.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import difflib
import hashlib
import json
from pathlib import Path
import random

from .aggregators import aggregate_candidate, build_paired_deltas, parent_weighted_dual_gate
from .data_guard import GROUPS, POOLS, canonical_hash, validate_pool_contract, freeze_selection
from .meta_agent import MatpoolMetaClient, MetaResponseError, write_json
from .offline_replay import sandbox_counterfactual_report
from .policy_sandbox import InvalidCandidate, apply_post_rules, call_meta_policy, run_policy
from .schemas import TaskExample, TaskPolicy
from .scoring import score_prediction

BASE_PROMPT = ("Answer the question accurately. For reading comprehension, use ONLY the given context. "
               "For math word problems, compute carefully. End with a single final line: Final Answer: <exact concise answer>")
CANDIDATE_FIELDS = {"system_prompt", "post_rules_code", "change_reason", "expected_improvements", "expected_invariants"}


def parse_task_candidate(obj, policy_id, parent_id, meta_id):
    if set(obj) != CANDIDATE_FIELDS or any(not isinstance(obj[k], str) for k in
                                          ("system_prompt", "post_rules_code", "change_reason")):
        raise InvalidCandidate("Task JSON schema mismatch")
    if not obj["system_prompt"].strip():
        raise InvalidCandidate("Empty prompt")
    for field in ("expected_improvements", "expected_invariants"):
        if not isinstance(obj[field], list) or any(not isinstance(x, str) for x in obj[field]):
            raise InvalidCandidate("Expected string list")
    run_policy(obj["post_rules_code"])
    return TaskPolicy(policy_id, parent_id, obj["system_prompt"], obj["post_rules_code"], meta_id,
                      obj["change_reason"], obj["expected_improvements"], obj["expected_invariants"])


def evaluate_policy(runner, tasks, policy, batch_size=None):
    batch_size = batch_size or getattr(runner, 'batch_size', 4)
    raw = runner.run_batch(tasks, policy.system_prompt, policy.policy_id,
                           max_new_tokens=256, batch_size=batch_size)
    rows = [{"answer": r.raw_output, "question": t.question, "context": t.context}
            for r, t in zip(raw, tasks)]
    outputs = apply_post_rules(policy.post_rules_code, rows)["outputs"]
    final = []
    for rec, answer in zip(raw, outputs):
        em, f1, extracted = score_prediction(rec.domain, answer, rec.gold_answer)
        final.append(replace(rec, em=em, f1=f1, extracted_answer=extracted,
                             metadata={**rec.metadata, "post_rules_output": answer,
                                       "raw_extracted_answer": rec.extracted_answer,
                                       "post_rules_sha256": hashlib.sha256(policy.post_rules_code.encode()).hexdigest()}))
    return raw, final


def inspect_candidate(parent, raw, final, tasks, policy, budget_k):
    deltas = build_paired_deltas(parent, final)
    gate = parent_weighted_dual_gate(deltas, budget_k)
    replay = sandbox_counterfactual_report(raw, tasks, policy.post_rules_code,
                                          [g.task_id for g in gate], deltas)
    # Directed repair also applies to per-item regressions hidden by a flat domain mean.
    replay['blocked'] = replay['blocked'] or any(d.outcome_bucket == 'regressed' for d in deltas)
    return {"aggregation": aggregate_candidate(policy.policy_id, deltas).to_dict(),
            "gate": [{"task_id": g.task_id, "risk_score": g.risk_score, "reason": g.reason}
                     for g in gate], "counterfactual": replay}


def adoption_allowed(report):
    agg = report["aggregation"]
    return (not report["counterfactual"]["blocked"] and agg["regressions"] == 0
            and agg["improvements"] > 0)


def append_journal(path, event, parent, candidate, report):
    diff = "".join(difflib.unified_diff(
        json.dumps(parent.to_dict(), ensure_ascii=False, indent=2).splitlines(True),
        json.dumps(candidate.to_dict(), ensure_ascii=False, indent=2).splitlines(True),
        fromfile=parent.policy_id, tofile=candidate.policy_id))
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(f"\n## {event}: {candidate.policy_id}\n\n")
        stream.write(f"Parent: {parent.policy_id}; Meta: {candidate.meta_snapshot_id}\n\n")
        stream.write("Model reason: " + candidate.change_reason + "\n\n```diff\n" + diff + "\n```\n\n")
        stream.write("```json\n" + json.dumps(report, ensure_ascii=False, indent=2) + "\n```\n")


def attempt_candidate(client, messages, purpose, pool, output, policy_id, parent, meta_id):
    entry = {"policy_id": policy_id, "parent_id": parent.policy_id, "meta_snapshot_id": meta_id,
             "purpose": purpose, "status": "invalid_candidate", "adopted": False}
    pool.append(entry)
    try:
        obj = client.request(messages, purpose)
        entry["model_json_unmodified"] = obj
        entry["model_json_sha256"] = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
        policy = parse_task_candidate(obj, policy_id, parent.policy_id, meta_id)
        entry.update(policy=policy.to_dict(), status="valid_candidate")
        return policy, entry
    except (InvalidCandidate, MetaResponseError) as exc:
        entry["error_type"] = type(exc).__name__
        return None, entry
    finally:
        write_json(output / "candidates_pool.json", pool)


def run_task_round(client, runner, parent_policy, parent_dev, tasks, meta_code, selected_cases,
                   feedback, pool, output, budget_k=4, prefix="round1", meta_id="meta_seed", repair=True):
    messages = call_meta_policy(meta_code, "build_proposal_messages", parent_policy.to_dict(), selected_cases, feedback)
    candidate, entry = attempt_candidate(client, messages, prefix + "_proposal", pool, output,
                                         prefix + "_candidate", parent_policy, meta_id)
    if candidate is None:
        return parent_policy, parent_dev, entry
    try:
        raw, final = evaluate_policy(runner, tasks, candidate)
        report = inspect_candidate(parent_dev, raw, final, tasks, candidate, budget_k)
    except InvalidCandidate as exc:
        entry.update(status="invalid_candidate", error_type=type(exc).__name__)
        write_json(output / "candidates_pool.json", pool)
        return parent_policy, parent_dev, entry
    entry.update(report=report, rollouts=[r.to_dict() for r in final])
    append_journal(output / "RSI_ITERATIONS.md", "Task proposal", parent_policy, candidate, report)
    if report["counterfactual"]["blocked"] and repair:
        entry["status"] = "blocked_pending_repair"
        write_json(output / "candidates_pool.json", pool)
        repair_messages = call_meta_policy(meta_code, "build_repair_messages", parent_policy.to_dict(),
                                           candidate.to_dict(), report["counterfactual"])
        repaired, repair_entry = attempt_candidate(client, repair_messages, prefix + "_repair", pool,
                                                   output, prefix + "_repaired", parent_policy, meta_id)
        entry["status"] = "blocked"
        if repaired is not None:
            try:
                raw2, final2 = evaluate_policy(runner, tasks, repaired)
                report2 = inspect_candidate(parent_dev, raw2, final2, tasks, repaired, budget_k)
                repair_entry.update(report=report2, rollouts=[r.to_dict() for r in final2])
                append_journal(output / "RSI_ITERATIONS.md", "One directed repair", candidate, repaired, report2)
                candidate, final, report, entry = repaired, final2, report2, repair_entry
            except InvalidCandidate as exc:
                repair_entry.update(status="invalid_candidate", error_type=type(exc).__name__)
                write_json(output / "candidates_pool.json", pool)
                return parent_policy, parent_dev, repair_entry
        else:
            write_json(output / "candidates_pool.json", pool)
            return parent_policy, parent_dev, repair_entry
    entry["adopted"] = adoption_allowed(report)
    entry["status"] = "adopted" if entry["adopted"] else "rejected"
    write_json(output / "candidates_pool.json", pool)
    append_journal(output / "RSI_ITERATIONS.md", "Adoption decision", parent_policy, candidate,
                   {"adopted": entry["adopted"], "criterion": "strict zero per-item regressions and positive gain; causal block veto"})
    return (candidate, final, entry) if entry["adopted"] else (parent_policy, parent_dev, entry)


def validate_meta_shadow(client, runner, parent_policy, old_code, new_code, train_tasks, dev_tasks,
                         feedback, pool, output, budget_k):
    """Equal one-proposal opportunities, same initial Task and same isolated probes."""
    probe_tasks = train_tasks + dev_tasks
    _, baseline = evaluate_policy(runner, probe_tasks, parent_policy)
    train_records = [r.to_dict() for r in baseline[:len(train_tasks)]]
    branches = {}
    for label, code in (("old", old_code), ("new", new_code)):
        cases = call_meta_policy(code, "select_learning_cases", train_records, 12)
        messages = call_meta_policy(code, "build_proposal_messages", parent_policy.to_dict(), cases, feedback)
        policy, entry = attempt_candidate(client, messages, "shadow_" + label, pool, output,
                                          "shadow_" + label, parent_policy, "meta_" + label)
        records = baseline
        if policy is not None:
            try:
                raw, proposed = evaluate_policy(runner, probe_tasks, policy)
                # Train labels are learning data; only dev probe may select the shadow Task.
                cut = len(train_tasks)
                report = inspect_candidate(baseline[cut:], raw[cut:], proposed[cut:], dev_tasks, policy, budget_k)
                entry.update(report=report, rollouts=[r.to_dict() for r in proposed],
                             adopted_in_shadow=adoption_allowed(report))
                if adoption_allowed(report):
                    records = proposed
                entry["status"] = "shadow_evaluated"
            except InvalidCandidate as exc:
                entry.update(status="invalid_candidate", error_type=type(exc).__name__)
        branches[label] = {"entry": entry, "records": records}
    old, new = branches["old"]["records"], branches["new"]["records"]
    cut = len(train_tasks)
    paired = build_paired_deltas(old, new)
    dev_gain = sum(d.cand_em - d.parent_em for d in paired[cut:])
    no_new_regressions = not any(d.outcome_bucket == "regressed" for d in paired)
    valid = all(b["entry"]["status"] == "shadow_evaluated" for b in branches.values())
    result = {"initial_task_id": parent_policy.policy_id, "opportunities_per_meta": 1,
              "train_meta_probe_ids": [t.task_id for t in train_tasks],
              "dev_meta_probe_ids": [t.task_id for t in dev_tasks],
              "paired_task_candidates_valid": valid,
              "dev_net_correct_gain_new_minus_old": dev_gain, "no_new_regressions": no_new_regressions,
              "promoted": valid and dev_gain > 0 and no_new_regressions,
              "branches": {k: {"policy_id": b["entry"]["policy_id"], "status": b["entry"]["status"],
                                "effective_em": [r.em for r in b["records"]]} for k, b in branches.items()}}
    write_json(output / "meta_shadow_validation.json", result)
    write_json(output / "candidates_pool.json", pool)
    return result


def independent_selections(parent, parent_dev, pool, main_policy):
    base = aggregate_candidate(parent.policy_id, build_paired_deltas(parent_dev, parent_dev)).to_dict()
    options = [(parent.policy_id, base)] + [(e["policy_id"], e["report"]["aggregation"])
                                           for e in pool if e.get("purpose", "").startswith("round") and "report" in e]
    result = {"B0": parent.policy_id, "M(fixed)": main_policy.policy_id, "M(self)": main_policy.policy_id}
    result.update({g: max(options, key=lambda x: x[1][field])[0] for g, field in
                   (("B1", "b1_mean_score"), ("B2", "b2_neg_mean_entropy"), ("B3", "b3_neg_cvar_delta_h"))})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-api-calls", type=int, default=6)
    parser.add_argument("--budget-k", type=int, default=4)
    parser.add_argument("--seed", type=int, choices=(43, 44, 45), default=43)
    parser.add_argument("--meta-self-update", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Use a fresh run directory; no silent repeat of a paid smoke")
    output.mkdir(parents=True)
    manifest_dir = Path(args.manifest_dir)
    manifest = json.loads((manifest_dir / "DATA_MANIFEST.json").read_text())
    ledger = json.loads((manifest_dir / "EXPOSURE_LEDGER.json").read_text())
    audit = validate_pool_contract(manifest["groups"], ledger["task_ids"])
    if not manifest.get("smoke") or any(manifest["groups"][g]["final"] for g in GROUPS):
        raise ValueError("This smoke entry requires empty final pools")
    source = json.loads((manifest_dir / "tasks.json").read_text())
    if manifest.get("tasks_sha256") and canonical_hash(source) != manifest["tasks_sha256"]:
        raise ValueError("Frozen task payload hash mismatch")
    for group in GROUPS:
        for pool in POOLS:
            if sorted(r["task_id"] for r in source[pool]) != sorted(manifest["groups"][group][pool]):
                raise ValueError("Task payload IDs differ from frozen pool contract")
    pools = {k: [TaskExample(**row) for row in v] for k, v in source.items() if k != "final"}
    for domain in ("hotpotqa", "twowiki", "gsm8k"):
        for phase in ("train", "dev"):
            if sum(t.domain == domain for k, tasks in pools.items() if k.startswith(phase) for t in tasks) != 6:
                raise ValueError("Smoke requires exactly 6 learning + 6 development per domain")
    write_json(output / "run_config.json", {**vars(args), **audit, "final_gold_read": False,
                                            "B3_rule": "minimum upper-tail CVaR(delta H), ties retain parent",
                                            "M_rule": "strict zero per-item regressions + positive net gain + no causal veto",
                                            "scope": "one-round engineering smoke; not a full fixed vs self experiment"})
    random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    from .local_logits_runner import LocalLogitsTaskRunner
    runner = LocalLogitsTaskRunner()
    client = MatpoolMetaClient(output / "api", args.max_api_calls)
    meta_code = Path(__file__).with_name("seed_meta_policy.py").read_text()
    run_policy(meta_code, kind="meta")
    (output / "meta_seed.py").write_text(meta_code)
    (output / "RSI_ITERATIONS.md").write_text("# RSI V2 smoke iteration audit\n\nAll model source is preserved verbatim; invalid candidates remain in denominator.\n")
    parent = TaskPolicy("seed_task", None, BASE_PROMPT, "AUDIT_RULES = []\n", "meta_seed", "frozen seed", [], [])
    _, train = evaluate_policy(runner, pools["train_task"], parent)
    _, dev = evaluate_policy(runner, pools["dev_task"], parent)
    write_json(output / "parent_rollouts.json", {"train_task": [r.to_dict() for r in train],
                                               "dev_task": [r.to_dict() for r in dev]})
    cases = call_meta_policy(meta_code, "select_learning_cases", [r.to_dict() for r in train], 12)
    candidates = []
    final_policy, final_dev, main_entry = run_task_round(client, runner, parent, dev, pools["dev_task"],
                                                        meta_code, cases, [], candidates, output, args.budget_k)
    meta_result = {"attempted": False, "promoted": False}
    if args.meta_self_update:
        meta_result = {"attempted": True, "promoted": False, "status": "invalid_candidate"}
        request = [{"role": "system", "content": (
            "Return ONLY strict JSON with exactly meta_policy_code (complete Python source string) and change_reason (string). "
            "Improve the executable Meta strategy, preserving select_learning_cases(train_records,max_cases=12), "
            "build_proposal_messages(parent_policy,selected_cases,feedback_history), and "
            "build_repair_messages(parent_policy,candidate_policy,counterfactual_report). "
            "Only pure re/string/math imports, string/list/dict operations, named functions and literal module constants. "
            "No reflection, file/network/process operations, classes, lambdas, decorators or leading-underscore names. "
            "Use the feedback to improve downstream Task proposals and preserve the strict Task JSON and AUDIT_RULES contract. "
            "Keep complete source concise enough for 3000 output tokens.")},
            {"role": "user", "content": json.dumps({"current_meta_policy": meta_code,
                "feedback": [{k: v for k, v in main_entry.items() if k not in {"rollouts", "model_json_unmodified"}}]}, ensure_ascii=False)}]
        try:
            obj = client.request(request, "meta_self_update")
            write_json(output / "meta_candidate_unmodified.json", obj)
            if set(obj) != {"meta_policy_code", "change_reason"} or not all(isinstance(x, str) for x in obj.values()):
                raise InvalidCandidate("Meta JSON schema mismatch")
            new_code = obj["meta_policy_code"]
            (output / "meta_candidate.py").write_text(new_code)
            run_policy(new_code, kind="meta")
            # Identical feedback and parent for both paired shadow arms.
            feedback = [{"policy_id": main_entry["policy_id"], "status": main_entry["status"],
                         "report": main_entry.get("report")}]
            result = validate_meta_shadow(client, runner, parent, meta_code, new_code,
                                           pools["train_meta_probe"], pools["dev_meta_probe"],
                                           feedback, candidates, output, args.budget_k)
            meta_result.update(result, status="shadow_validated", model_reason=obj["change_reason"])
            with (output / "RSI_ITERATIONS.md").open("a") as journal:
                journal.write("\n## Meta self update\n\nModel reason: " + obj["change_reason"] + "\n\n```diff\n" +
                              "".join(difflib.unified_diff(meta_code.splitlines(True), new_code.splitlines(True),
                                                          fromfile="meta_seed.py", tofile="meta_candidate.py")) +
                              "\n```\n\n```json\n" + json.dumps(meta_result, indent=2) + "\n```\n")
        except (InvalidCandidate, MetaResponseError) as exc:
            meta_result["error_type"] = type(exc).__name__
    effective_code = (output / "meta_candidate.py").read_text() if meta_result["promoted"] else meta_code
    (output / "meta_policy_next.py").write_text(effective_code)
    write_json(output / "meta_self_update.json", meta_result)
    selections = independent_selections(parent, dev, candidates, final_policy)
    freeze_selection(output / "selection.before-final.json", selections, audit["pool_id_sha256"])
    usage = client.write_usage_summary()
    write_json(output / "usage_receipt.json", usage)
    write_json(output / "candidates_pool.json", candidates)
    write_json(output / "smoke_report.json", {"seed": args.seed, "task_candidates_attempted": len(candidates),
        "invalid_task_candidates": sum(e["status"] == "invalid_candidate" for e in candidates),
        "main_task_policy_selected": final_policy.policy_id,
        "main_proposal_status": main_entry["status"], "meta_self_update": meta_result,
        "selections": selections, "usage": usage, "final_gold_read": False,
        "human_modified_model_patch": False,
        "stage3_complete": main_entry["status"] != "invalid_candidate" and
            (not args.meta_self_update or (meta_result.get("status") == "shadow_validated"
             and meta_result.get("paired_task_candidates_valid", False)))})
    print(json.dumps({"output": str(output), "actual_api_calls": usage["actual_api_calls"],
                      "meta_status": meta_result.get("status")}), flush=True)


if __name__ == "__main__":
    main()
