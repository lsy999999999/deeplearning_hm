"""Recover the blocked self-edit without changing any model-authored patch.

Fixes the controller's rejection of pre-existing getattr in the Task seed.
The original attempt, receipts, freeze, and rejection remain unchanged.
"""
import argparse
import ast
import asyncio
import getpass
import json
from pathlib import Path

from openai import AsyncOpenAI
import run_meta_self_repair as loop
from run_upstream_diagnosis import BudgetClient, apply_edits, decode, digest, dump
from flashrsi.core.snapshot import Snapshot

ORIGINAL_VALIDATOR = loop.validate_code


def corrected_validator(source, kind, original=None):
    if kind == "meta":
        return ORIGINAL_VALIDATOR(source, kind, original)
    # The inherited module already uses getattr. Reject introducing forbidden
    # names, while permitting identical inherited uses outside repair scope.
    forbidden = {"open", "exec", "eval", "compile", "__import__", "input", "getattr", "setattr", "globals", "locals", "vars", "breakpoint"}
    before, after = ast.parse(original), ast.parse(source)
    old_uses = [ast.dump(n) for n in ast.walk(before) if isinstance(n, ast.Name) and n.id in forbidden]
    new_uses = [ast.dump(n) for n in ast.walk(after) if isinstance(n, ast.Name) and n.id in forbidden]
    if new_uses != old_uses:
        raise ValueError("Task introduced new execution or I/O names")
    # Run all original structural/scope checks after masking only inherited
    # references in validator copies. No candidate source bytes are changed.
    class MaskInherited(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in forbidden:
                node.id = "inherited_reference_" + node.id
            return node
    ORIGINAL_VALIDATOR(ast.unparse(MaskInherited().visit(after)), kind,
                       ast.unparse(MaskInherited().visit(before)))


def prepare(parent, root):
    parent = parent.resolve()
    loop.verify(parent)
    root.mkdir(parents=True, exist_ok=False)
    (root / "cases.sealed.json").write_bytes((parent / "cases.sealed.json").read_bytes())
    previous = json.loads((parent / "summary.json").read_text())
    old_protocol = json.loads((parent / "freeze.json").read_text())["protocol"]
    inherited = sorted({n.id for n in ast.walk(ast.parse((parent / "seed_task" / loop.TASK_PATH).read_text()))
                        if isinstance(n, ast.Name) and n.id in {"getattr", "open", "eval", "exec"}})
    dump(root / "freeze.json", {
        "parent": str(parent.relative_to(loop.ROOT)), "driver_sha256": digest(Path(__file__).read_bytes()),
        "original_driver_sha256": digest(Path(loop.__file__).read_bytes()),
        "parent_files": {str(p.relative_to(parent)): digest(p.read_bytes()) for p in parent.rglob("*") if p.is_file() and "__pycache__" not in p.parts},
        "files": {"cases.sealed.json": digest((root / "cases.sealed.json").read_bytes())},
        "controller_fix": {"problem": "Task validation rejected inherited getattr as if newly introduced",
                           "inherited_names": inherited, "patch_content_changed_by_controller": False},
        "remaining_protocol": {**old_protocol, "max_requests": old_protocol["max_requests"] - previous["api_requests"],
                               "max_reported_tokens": old_protocol["max_reported_tokens"] - previous["tokens"],
                               "max_reserved_bytes_plus_output": 250000},
        "retry_policy": "At most two explicit Meta self-edit proposals with rejection feedback, then one Task proposal under the actually revised executable policy. No transport retries.",
        "selection": "Same learning acceptance as parent; final outcomes remain unavailable to Meta. Old final checks had no candidate to evaluate and are not fed back."})


def verify(root):
    freeze = json.loads((root / "freeze.json").read_text())
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"] or digest(Path(loop.__file__).read_bytes()) != freeze["original_driver_sha256"]:
        raise ValueError("Frozen recovery/controller code changed")
    parent = loop.ROOT / freeze["parent"]
    for name, sha in freeze["parent_files"].items():
        if digest((parent / name).read_bytes()) != sha:
            raise ValueError("Original attempt changed: " + name)
    for name, sha in freeze["files"].items():
        if digest((root / name).read_bytes()) != sha:
            raise ValueError("Recovery input changed")
    return freeze, parent


async def execute(root):
    freeze, parent = verify(root)
    dump(root / "STARTED.json", {"controller_recovery": True})
    loop.validate_code = corrected_validator
    (root / "snapshots").mkdir()
    m0 = Snapshot.load(parent / "snapshots/M0.json")
    t0 = Snapshot.load(parent / "snapshots/T0.json")
    m0.save(root / "snapshots/M0.json")
    t0.save(root / "snapshots/T0.json")
    reply0 = json.loads((parent / "task-repair-M0.raw.json").read_text())
    t_m0 = loop.commit_model_edit(root, t0, loop.TASK_PATH, loop.source_of(t0, loop.TASK_PATH), reply0, "T-by-M0", "task")
    base_rows = loop.checked_evaluate(root, t0, "T0", "learning")
    m0_rows = loop.checked_evaluate(root, t_m0, "T-by-M0", "learning")
    comparison0 = loop.compare(base_rows, m0_rows)
    dump(root / "M0-recovered.json", {"original_model_reply_sha256": digest((parent / "task-repair-M0.raw.json").read_bytes()),
         "comparison": comparison0, "model_reply_reused_without_change": True})
    evidence = json.loads((parent / "meta-visible-learning.json").read_text())
    # Self-edit receives evaluation feedback, own source and its mistaken
    # operation, without a second copy of the Task code to confuse targets.
    compact_evidence = [{k: v for k, v in r.items() if k != "context"} for r in evidence]
    self_feedback = {"previous_task_repair_reason": reply0["reason"], "task_execution": m0_rows,
                     "comparison": comparison0,
                     "previous_self_edit_rejection": "You returned a Task regex edit in self mode; the actual target was runtime/repair_policy.py. Your old substring was absent there.",
                     "controller_correction": freeze["controller_fix"]}
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=120)
    api = BudgetClient(client, root, freeze["remaining_protocol"])
    meta = None
    for attempt in range(2):
        source = loop.source_of(m0, loop.META_PATH)
        messages = loop.execute_policy(source, "self", source, compact_evidence, self_feedback)
        messages.append({"role": "user", "content":
            "EDIT TARGET: runtime/repair_policy.py of YOUR Meta Agent. Return JSON {\"reason\":\"...\",\"source\":\"complete revised Python file\"}. "
            "Do not return a Task code edit. The provided target_source is the complete editable file. "
            "Keep the two function interfaces and both modes; no model/backend/budget/grader changes. "
            "Your revised code will immediately be loaded to construct the next Task-repair request."})
        raw = await api.call(f"meta-self-edit-{attempt+1}", messages, 6500)
        response = decode(raw)
        dump(root / f"meta-self-edit-{attempt+1}.raw.json", response)
        try:
            if not isinstance(response.get("source"), str) or not isinstance(response.get("reason"), str):
                raise ValueError("Self-edit must return complete source and reason")
            edit = {"reason": response["reason"], "edits": [{"old": source, "new": response["source"]}]}
            meta = loop.commit_model_edit(root, m0, loop.META_PATH, source, edit, "M1", "meta")
            break
        except Exception as error:
            failure = {"type": type(error).__name__, "error": str(error)}
            dump(root / f"meta-self-edit-{attempt+1}.rejected.json", failure)
            self_feedback["latest_rejection"] = failure
    trial = None
    if meta is not None:
        task_source = loop.source_of(t0, loop.TASK_PATH)
        policy = loop.source_of(meta, loop.META_PATH)
        feedback = [{"meta_version": "M0", "patch": reply0, "comparison": comparison0, "executed_results": m0_rows}]
        messages = loop.execute_policy(policy, "task", loop.excerpts(task_source), evidence, feedback)
        dump(root / "executed-policy-M1.json", {"meta_snapshot": meta.id, "policy_sha256": digest(policy.encode()),
             "messages_sha256": digest(messages), "loaded_after_self_edit": True})
        raw = await api.call("task-repair-by-M1", messages, 6500)
        reply = decode(raw)
        dump(root / "task-repair-M1.raw.json", reply)
        try:
            candidate = loop.commit_model_edit(root, t0, loop.TASK_PATH, task_source, reply, "T-by-M1", "task")
            rows = loop.checked_evaluate(root, candidate, "T-by-M1", "learning")
            trial = {"task_snapshot": candidate.id, "comparison_to_seed": loop.compare(base_rows, rows),
                     "comparison_to_M0": loop.compare(m0_rows, rows)}
        except Exception as error:
            trial = {"task_snapshot": None, "error": str(error), "error_type": type(error).__name__}
        dump(root / "M1-task-feedback.json", trial)
    adopt_task_m1 = bool(trial and trial["task_snapshot"] and loop.acceptable(trial["comparison_to_seed"]))
    adopt_meta = adopt_task_m1 and loop.acceptable(trial["comparison_to_M0"])
    chosen_task = trial["task_snapshot"] if adopt_task_m1 else (t_m0.id if loop.acceptable(comparison0) else t0.id)
    selection = {"meta_self_edit_executed": meta is not None,
                 "revised_meta_used_for_task_patch": trial is not None,
                 "meta_snapshot_selected_on_learning": meta.id if adopt_meta else m0.id,
                 "meta_self_edit_promoted_on_learning": adopt_meta,
                 "task_snapshot_selected_on_learning": chosen_task,
                 "task_selected_from": "M1" if adopt_task_m1 else ("M0" if chosen_task == t_m0.id else "seed"),
                 "M0_comparison": comparison0, "M1_trial": trial,
                 "final_not_yet_revealed": True,
                 "comparison_caveat": "M1 policy and extra feedback both differ; one paired challenge is not an isolated policy-effect estimate."}
    dump(root / "selection.before-final.json", selection)
    final_base = loop.checked_evaluate(root, t0, "T0", "final")
    finals = []
    for label in ["T-by-M0", "T-by-M1"]:
        path = root / f"snapshots/{label}.json"
        if path.exists():
            rows = loop.checked_evaluate(root, Snapshot.load(path), label, "final")
            finals.append({"label": label, "comparison": loop.compare(final_base, rows)})
    old = json.loads((parent / "summary.json").read_text())
    summary = {**selection, "final_not_yet_revealed": False, "final_comparisons": finals,
               "new_api_requests": api.calls, "new_tokens": api.tokens,
               "combined_api_requests": old["api_requests"]+api.calls, "combined_tokens": old["tokens"]+api.tokens,
               "repository_default_agent_deployed": False}
    dump(root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.parent, args.output)
    else:
        asyncio.run(execute(args.output))
