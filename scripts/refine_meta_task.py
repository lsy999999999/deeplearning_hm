"""One remaining model repair, using the actually self-modified Meta policy."""
import argparse
import asyncio
import getpass
import json
from pathlib import Path

from openai import AsyncOpenAI
from flashrsi.core.snapshot import Snapshot
import run_meta_self_repair as loop
from continue_meta_self_repair import corrected_validator, verify as verify_recovery
from run_upstream_diagnosis import BudgetClient, decode, digest, dump


def prepare(recovery, root):
    recovery = recovery.resolve()
    verify_recovery(recovery)
    root.mkdir(parents=True, exist_ok=False)
    root.joinpath("cases.sealed.json").write_bytes((recovery / "cases.sealed.json").read_bytes())
    summary = json.loads((recovery / "summary.json").read_text())
    dump(root / "freeze.json", {"recovery": str(recovery.relative_to(loop.ROOT)),
         "driver_sha256": digest(Path(__file__).read_bytes()),
         "parent_files": {str(p.relative_to(recovery)): digest(p.read_bytes()) for p in recovery.rglob("*") if p.is_file() and "__pycache__" not in p.parts},
         "cases_sha256": digest((root / "cases.sealed.json").read_bytes()),
         "protocol": {"target_model": "DeepSeek-V4-Flash", "max_requests": 5-summary["combined_api_requests"],
                      "max_reported_tokens": 80000-summary["combined_tokens"],
                      "max_reserved_bytes_plus_output": 130000, "retries": 0},
         "feedback": "M1 produced the exact same patch as M0. Continue from its current Task child and use only learning outcomes, never final outcomes.",
         "visible_selection": "All learning function controls plus the original two-actor focal boundary and four archived controls, current outputs attached.",
         "acceptance": "Strict learning improvement over current T-by-M1, no per-case regressions. Selection frozen before final replay. This is a further Task step under M1, not a controlled M0/M1 comparison."})


def verify(root):
    f = json.loads((root / "freeze.json").read_text())
    if digest(Path(__file__).read_bytes()) != f["driver_sha256"] or digest((root / "cases.sealed.json").read_bytes()) != f["cases_sha256"]:
        raise ValueError("Frozen continuation changed")
    parent = loop.ROOT / f["recovery"]
    for name, sha in f["parent_files"].items():
        if digest((parent / name).read_bytes()) != sha:
            raise ValueError("Parent changed")
    return f, parent


async def execute(root):
    frozen, parent = verify(root)
    dump(root / "STARTED.json", {"one_remaining_request": True})
    loop.validate_code = corrected_validator
    (root / "snapshots").mkdir()
    meta = Snapshot.load(parent / "snapshots/M1.json")
    task = Snapshot.load(parent / "snapshots/T-by-M1.json")
    meta.save(root / "snapshots/M1.json")
    task.save(root / "snapshots/T1.json")
    prior_rows = json.loads((parent / "evaluations/T-by-M1-learning.json").read_text())
    by_id = {r["id"]: r for r in prior_rows}
    cases = json.loads((root / "cases.sealed.json").read_text())
    visible = [c for c in cases if c["split"] == "learning" and
               (c["mode"] == "function_boundary" or c["id"] == "5abef05f5542993fe9a41dab" or
                c["task"].get("source") == "supplementary_archived_baseline")]
    evidence = [{"case_id": c["id"], "question": c["task"]["question"], "context": c["task"]["context"],
                 "draft": c["draft"], "observed": by_id[c["id"]], "expected": c["task"]["expected"], "provenance": c["mode"]} for c in visible]
    dump(root / "meta-visible-learning.json", evidence)
    feedback = {"actual_result": "Your revised Meta produced the exact same Task code as original Meta. No additional gain from self-edit.",
                "continue_from": task.id,
                "learning_results": prior_rows,
                "instruction": "Inspect the remaining learning failures. Revise the current code with a reusable mechanism if possible. Do not repeat the already applied edit. Do not infer missing evidence from a name's position. Retain all successes."}
    policy, source = loop.source_of(meta, loop.META_PATH), loop.source_of(task, loop.TASK_PATH)
    messages = loop.execute_policy(policy, "task", loop.excerpts(source), evidence, feedback)
    dump(root / "executed-policy-M1.json", {"meta_snapshot": meta.id, "policy_sha256": digest(policy.encode()),
                                            "messages_sha256": digest(messages), "actual_task_parent": task.id})
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=120)
    api = BudgetClient(client, root, frozen["protocol"])
    raw = await api.call("task-refinement-by-M1", messages, 5500)
    response = decode(raw)
    dump(root / "task-refinement.raw.json", response)
    candidate, comparison = None, None
    try:
        candidate = loop.commit_model_edit(root, task, loop.TASK_PATH, source, response, "T2", "task")
        rows = loop.checked_evaluate(root, candidate, "T2", "learning")
        comparison = loop.compare(prior_rows, rows)
        dump(root / "task-feedback.json", comparison)
    except Exception as error:
        dump(root / "task-feedback.json", {"type": type(error).__name__, "error": str(error)})
    accepted = bool(comparison and loop.acceptable(comparison))
    selection = {"meta_snapshot_used": meta.id, "task_parent": task.id,
                 "task_candidate": candidate.id if candidate else None,
                 "task_selected_on_learning": candidate.id if accepted else task.id,
                 "accepted_on_learning": accepted, "comparison": comparison,
                 "final_not_yet_revealed": True}
    dump(root / "selection.before-final.json", selection)
    final = None
    if candidate:
        final_rows = loop.checked_evaluate(root, candidate, "T2", "final")
        final = loop.compare(json.loads((parent / "evaluations/T-by-M1-final.json").read_text()), final_rows)
    previous = json.loads((parent / "summary.json").read_text())
    summary = {**selection, "final_not_yet_revealed": False, "final_comparison_to_T1": final,
               "new_api_requests": api.calls, "new_tokens": api.tokens,
               "combined_api_requests": previous["combined_api_requests"] + api.calls,
               "combined_tokens": previous["combined_tokens"] + api.tokens,
               "meta_strategy_gain_isolated": False}
    dump(root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute"])
    p.add_argument("--recovery", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.recovery, a.output)
    else:
        asyncio.run(execute(a.output))
