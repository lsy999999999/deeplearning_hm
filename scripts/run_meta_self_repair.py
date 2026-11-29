"""Execute self-modifying Meta code, then its Task patches, with frozen tests.

Uses native FlashRSI Snapshots for two separate lineages. Model replies supply
all edits after the seed; the controller never writes a repair on its behalf.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import getpass
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from openai import AsyncOpenAI
from flashrsi.core.snapshot import Snapshot
from run_upstream_diagnosis import ROOT, BudgetClient, apply_edits, decode, digest, dump, grade, load_module, run_boundary

UPSTREAM = ROOT / "results/upstream-diagnosis-20261129"
CONSERVATIVE = ROOT / "results/conservative-repair-20261129"
META_PATH = "runtime/repair_policy.py"
TASK_PATH = "middleware/answer_normalizer.py"
HELPERS = {"_first_name_in_conjunction", "_question_expects_multiple_people", "_deterministic_rescues"}


def source_of(snapshot, path):
    return snapshot.files[path].content.decode()


def validate_code(source, kind, original=None):
    tree = ast.parse(source)
    forbidden = {"open", "exec", "eval", "compile", "__import__", "input", "getattr", "setattr", "globals", "locals", "vars", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ValueError("Forbidden execution or I/O")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Dunder access is not part of this repair interface")
        if kind == "meta" and isinstance(node, (ast.Import, ast.ImportFrom)):
            if not isinstance(node, ast.Import) or any(n.name != "json" for n in node.names):
                raise ValueError("Meta policy may import json only")
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if kind == "meta":
        for name, args in [("select_evidence", ["evidence"]), ("build_messages", ["mode", "target_source", "evidence", "feedback"])]:
            if name not in functions or [a.arg for a in functions[name].args.args] != args:
                raise ValueError("Meta policy interface changed")
    elif original:
        before = ast.parse(original)
        old_functions = {n.name: n for n in before.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for name, node in old_functions.items():
            if name not in functions or ast.dump(node.args) != ast.dump(functions[name].args):
                raise ValueError("Task function interface changed: " + name)
            if name not in HELPERS and ast.dump(node) != ast.dump(functions[name]):
                raise ValueError("Changed Task code outside deterministic repair scope: " + name)
        old_other = [ast.dump(n) for n in before.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        new_other = [ast.dump(n) for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if old_other != new_other:
            raise ValueError("Changed Task imports or global constants")


def excerpts(source):
    lines = source.splitlines(True)
    return "\n\n".join("".join(lines[n.lineno-1:n.end_lineno]) for n in ast.parse(source).body
                         if isinstance(n, ast.FunctionDef) and n.name in HELPERS)


def clean_env():
    return {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}


def execute_policy(source, mode, target, evidence, feedback):
    validate_code(source, "meta")
    # A fresh isolated process ensures the revised file really controls the
    # next request, and prevents retaining a previously loaded policy module.
    runner = "import json,sys; p=json.load(sys.stdin); ns={}; exec(compile(p.pop('source'),'<meta-policy>','exec'),ns); print(json.dumps(ns['build_messages'](**p),ensure_ascii=False))"
    result = subprocess.run([sys.executable, "-I", "-B", "-c", runner],
                            input=json.dumps({"source": source, "mode": mode, "target_source": target,
                                              "evidence": evidence, "feedback": feedback}),
                            text=True, capture_output=True, timeout=10, env=clean_env(), check=True)
    messages = json.loads(result.stdout)
    if not isinstance(messages, list) or not 1 <= len(messages) <= 4:
        raise ValueError("Meta did not build a bounded message list")
    if any(not isinstance(m, dict) or m.get("role") not in {"system", "user"} or not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("Invalid Meta messages")
    if len(json.dumps(messages)) > 110000:
        raise ValueError("Meta input exceeded controller limit")
    return messages


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    for root in [UPSTREAM, CONSERVATIVE]:
        for name, sha in json.loads((root / "MANIFEST.sha256.json").read_text()).items():
            if digest((root / name).read_bytes()) != sha:
                raise ValueError("Prior artifacts changed")
    meta = output / "seed_meta" / META_PATH
    meta.parent.mkdir(parents=True)
    meta.write_bytes((ROOT / "experiments/meta_self_repair_seed" / META_PATH).read_bytes())
    task = output / "seed_task" / TASK_PATH
    task.parent.mkdir(parents=True)
    # D is the earlier model-authored repair whose failure started this work.
    task.write_bytes((UPSTREAM / "followup/repaired.py").read_bytes())
    cases = []
    for record in json.loads((CONSERVATIVE / "recorded-inputs.json").read_text()):
        cases.append({"id": record["task"]["task_id"], "split": "learning", "mode": "recorded_boundary",
                      "task": record["task"], "draft": record["draft"], "replies": record["side_calls"]})
    controls = json.loads((CONSERVATIVE / "constructed-controls.json").read_text())
    for t in controls:
        # The first entity and the already seen single-person failures are
        # development feedback. The second entity is withheld from Meta.
        index = int(t["task_id"].split("-")[-1])
        cases.append({"id": t["task_id"], "split": "final" if 6 <= index < 12 else "learning",
                      "mode": "function_boundary", "task": t, "draft": t["draft"]})
    old = json.loads((UPSTREAM / "REPLAY_VALIDATION.json").read_text())["posthoc_plural_probe"]
    focal = next(c for c in cases if c["id"] == "5abef05f5542993fe9a41dab")["task"]
    cases.append({"id": "known-paraphrase-failure", "split": "learning", "mode": "function_boundary",
                  "task": {**focal, "task_id": "known-paraphrase-failure", "question": old["question"]}, "draft": old["fixed_input"]})
    for i, (question, context, draft, expected) in enumerate([
        ("Who directed Jade River?", "Jade River was directed by Iris Lane. Leon Marsh starred in Jade River.", "Leon Marsh and Iris Lane", "Iris Lane"),
        ("Who directed Jade River?", "Jade River was directed by Iris Lane. Leon Marsh starred in Jade River.", "Iris Lane and Leon Marsh", "Iris Lane"),
        ("Who make up the cast of Jade River?", "Jade River stars Iris Lane and Leon Marsh.", "Iris Lane and Leon Marsh", "Iris Lane and Leon Marsh"),
        ("Who directed Jade River?", "Jade River was directed by Iris Lane and Leon Marsh.", "Iris Lane and Leon Marsh", "Iris Lane and Leon Marsh"),
        ("Who directed Jade River?", "Iris Lane directed Copper Hill. Leon Marsh directed Jade River.", "Iris Lane and Leon Marsh", "Leon Marsh"),
        ("Who directed Jade River?", "Iris Lane and Leon Marsh attended a screening of Jade River.", "Iris Lane and Leon Marsh", "Iris Lane and Leon Marsh"),
        ("Who directed Jade River?", "Jade River was not directed by Iris Lane. It was directed by Leon Marsh.", "Iris Lane and Leon Marsh", "Leon Marsh"),
        ("Who directed Jade River?", "The director of Jade River was Leon Marsh; Iris Lane performed in it.", "Iris Lane and Leon Marsh", "Leon Marsh"),
    ]):
        tid = f"new-control-{i:02d}"
        cases.append({"id": tid, "split": "final", "mode": "function_boundary", "draft": draft,
                      "task": {"task_id": tid, "question": question, "context": context, "expected": expected,
                               "source": "new_constructed_control; unknown-role expects preservation, not QA gold"}})
    dump(output / "cases.sealed.json", cases)
    dump(output / "freeze.json", {
        "driver_sha256": digest(Path(__file__).read_bytes()),
        "files": {str(p.relative_to(output)): digest(p.read_bytes()) for p in output.rglob("*") if p.is_file()},
        "protocol": {"target_model": "DeepSeek-V4-Flash", "max_requests": 5, "max_reported_tokens": 80000,
                     "max_reserved_bytes_plus_output": 450000, "retries": 0, "temperature": 0,
                     "thinking": "disabled", "max_task_versions": 3, "max_meta_self_edits": 2},
        "task_parent": "previous model-authored D, kept independent of human-authored E/F",
        "selection": "Task: strict learning gain over D with no regressions. Meta: a revised policy must yield a better learning Task repair than M0 with no per-case regressions. Freeze decisions before final checks. Final failures cannot be fed back in this run.",
        "scope": "Executable compact Meta repair policy and Task component self-edit loop; fixed old QA/side responses. Final synthetic checks withheld from Meta, not independent real-world QA.",
        "visible_learning_selection": "All function controls, recorded drafts/references containing ' and ', and all four supplementary archived drafts. All 27 learning boundaries are evaluated; omit unrelated full contexts to bound input cost.",
        "controller_files": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in [
            ROOT / "scripts/run_upstream_diagnosis.py", ROOT / "FlashRSI/flashrsi/core/snapshot.py"]}})


def verify(root):
    freeze = json.loads((root / "freeze.json").read_text())
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"]:
        raise ValueError("Frozen loop changed")
    for path, sha in freeze["files"].items():
        if digest((root / path).read_bytes()) != sha:
            raise ValueError("Frozen input changed: " + path)
    for path, sha in freeze["controller_files"].items():
        if digest((ROOT / path).read_bytes()) != sha:
            raise ValueError("Frozen dependency changed: " + path)
    return freeze


async def evaluate(source_path, cases):
    module = load_module(source_path.resolve())
    rows = []
    for case in cases:
        try:
            if case["mode"] == "recorded_boundary":
                boundary = await run_boundary(source_path.resolve(), case["task"], case["draft"], replies=case["replies"])
                answer = boundary["output"]
            else:
                t = case["task"]
                answer = module._deterministic_rescues(t["context"], t["question"], case["draft"]) or case["draft"]
            rows.append({"id": case["id"], "valid": True, "output": answer, **grade(answer, case["task"])})
        except Exception as error:
            rows.append({"id": case["id"], "valid": False, "error": type(error).__name__ + ": " + str(error)[:300], "exact_match": 0})
    return rows


def checked_evaluate(root, snapshot, label, split):
    with snapshot.check_out() as folder:
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "evaluate",
                                 "--output", str(root.resolve()), "--source", str(folder / TASK_PATH), "--split", split],
                                capture_output=True, text=True, timeout=30, env=clean_env(), check=True)
    rows = json.loads(result.stdout)
    dump(root / f"evaluations/{label}-{split}.json", rows)
    return rows


def compare(before, after):
    previous = {r["id"]: r for r in before}
    return {"usable": all(r["valid"] for r in after), "n": len(after),
            "before_correct": sum(r["exact_match"] for r in before), "after_correct": sum(r["exact_match"] for r in after),
            "regressions": [r["id"] for r in after if r["exact_match"] < previous[r["id"]]["exact_match"]],
            "improvements": [r["id"] for r in after if r["exact_match"] > previous[r["id"]]["exact_match"]]}


def acceptable(comparison):
    return comparison["usable"] and bool(comparison["improvements"]) and not comparison["regressions"]


def commit_model_edit(root, parent, path, source, reply, label, kind):
    repaired = apply_edits(source, reply)
    validate_code(repaired, kind, source)
    if kind == "meta":
        for mode in ["self", "task"]:
            execute_policy(repaired, mode, "sample source", [], [])
    with parent.check_out() as folder:
        (folder / path).write_text(repaired)
        child = parent.commit(folder)
    child.save(root / "snapshots" / f"{label}.json")
    directory = root / "versions" / label
    (directory / path).parent.mkdir(parents=True, exist_ok=True)
    (directory / path).write_text(repaired)
    patch = "".join(difflib.unified_diff(source.splitlines(True), repaired.splitlines(True), fromfile=parent.id+"/"+path, tofile=child.id+"/"+path))
    (directory / "change.diff").write_text(patch)
    dump(directory / "change.json", {"subject": kind, "parent_snapshot": parent.id, "snapshot": child.id,
                                      "path": path, "model_reason": reply["reason"], "source_sha256": digest(repaired.encode())})
    return child


async def execute(root):
    freeze = verify(root)
    dump(root / "STARTED.json", {"self_edit_enabled": True})
    (root / "snapshots").mkdir()
    meta = Snapshot.from_directory(root / "seed_meta", agent_type="compact_repair_meta", component_rules={"code": ("runtime/**",)})
    task = Snapshot.from_directory(root / "seed_task", agent_type="task_component", component_rules={"code": ("middleware/**",)})
    meta.save(root / "snapshots/M0.json")
    task.save(root / "snapshots/T0.json")
    cases = json.loads((root / "cases.sealed.json").read_text())
    learning = [c for c in cases if c["split"] == "learning"]
    baseline = checked_evaluate(root, task, "T0", "learning")
    evidence = [{"case_id": c["id"], "question": c["task"]["question"], "context": c["task"]["context"],
                 "draft": c["draft"], "observed": r, "expected": c["task"]["expected"],
                 "provenance": c["mode"]} for c, r in zip(learning, baseline, strict=True)
                if (c["mode"] != "recorded_boundary" or " and " in c["draft"] + c["task"]["expected"]
                    or c["task"].get("source") == "supplementary_archived_baseline")]
    # Learning targets may guide repair; final targets never enter Meta input.
    dump(root / "meta-visible-learning.json", evidence)
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=120)
    api = BudgetClient(client, root, freeze["protocol"])
    feedback, trials = [], []
    original_meta = meta
    for iteration in range(3):
        meta_label = f"M{iteration}"
        if iteration:
            source = source_of(meta, META_PATH)
            messages = execute_policy(source, "self", source, evidence, feedback)
            raw = await api.call(f"meta-self-edit-{iteration}", messages, 6500)
            reply = decode(raw)
            dump(root / f"self-edit-{iteration}.raw.json", reply)
            try:
                meta = commit_model_edit(root, meta, META_PATH, source, reply, meta_label, "meta")
            except Exception as error:
                dump(root / f"self-edit-{iteration}.rejected.json", {"error": str(error), "type": type(error).__name__})
                break
        # Every Meta version gets the same Task seed and learning evidence.
        task_source = source_of(task, TASK_PATH)
        policy = source_of(meta, META_PATH)
        messages = execute_policy(policy, "task", excerpts(task_source), evidence, feedback)
        dump(root / f"executed-policy-{meta_label}.json", {"meta_snapshot": meta.id,
            "policy_sha256": digest(policy.encode()), "mode": "task", "messages_sha256": digest(messages)})
        raw = await api.call(f"task-repair-by-{meta_label}", messages, 6500)
        reply = decode(raw)
        dump(root / f"task-repair-{meta_label}.raw.json", reply)
        label = f"T-by-{meta_label}"
        try:
            candidate = commit_model_edit(root, task, TASK_PATH, task_source, reply, label, "task")
            result = checked_evaluate(root, candidate, label, "learning")
            comparison = compare(baseline, result)
            entry = {"meta": meta_label, "meta_snapshot": meta.id, "task_snapshot": candidate.id,
                     "comparison": comparison, "accepted_task_on_learning": acceptable(comparison)}
            feedback.append({"meta_version": meta_label, "patch": reply, "comparison": comparison, "executed_results": result})
        except Exception as error:
            entry = {"meta": meta_label, "meta_snapshot": meta.id, "task_snapshot": None,
                     "accepted_task_on_learning": False, "error": str(error), "error_type": type(error).__name__}
            feedback.append({"meta_version": meta_label, "patch": reply, "execution_error": entry})
        trials.append(entry)
        dump(root / f"feedback-{meta_label}.json", feedback[-1])
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        # Always execute at least one genuine self-edit; no endless polishing.
        if iteration >= 1 and entry["accepted_task_on_learning"]:
            break
    valid = [t for t in trials if t["task_snapshot"] and t["accepted_task_on_learning"]]
    best = max(valid, key=lambda t: t["comparison"]["after_correct"], default=None)
    task_selection = best["task_snapshot"] if best else task.id
    revised_best = max([t for t in valid if t["meta"] != "M0"], key=lambda t: t["comparison"]["after_correct"], default=None)
    meta_accept = False
    if revised_best:
        first_rows = json.loads((root / "evaluations/T-by-M0-learning.json").read_text()) if trials[0]["task_snapshot"] else baseline
        revised_rows = json.loads((root / f"evaluations/T-by-{revised_best['meta']}-learning.json").read_text())
        meta_accept = acceptable(compare(first_rows, revised_rows))
    selection = {"task_snapshot_selected_on_learning": task_selection,
                 "meta_snapshot_selected_on_learning": revised_best["meta_snapshot"] if meta_accept else original_meta.id,
                 "meta_self_edit_promoted_on_learning": meta_accept, "trials": trials,
                 "final_not_yet_revealed": True, "policy_effect_and_extra_feedback_not_isolated": True}
    dump(root / "selection.before-final.json", selection)
    final_base = checked_evaluate(root, task, "T0", "final")
    finals = []
    for trial in trials:
        if trial["task_snapshot"]:
            snap = Snapshot.load(root / f"snapshots/T-by-{trial['meta']}.json")
            result = checked_evaluate(root, snap, "T-by-"+trial["meta"], "final")
            finals.append({"meta": trial["meta"], "comparison": compare(final_base, result)})
    dump(root / "summary.json", {**selection, "final_not_yet_revealed": False,
         "final_comparisons": finals, "api_requests": api.calls, "tokens": api.tokens,
         "actual_meta_self_edits": sum(1 for p in (root / "versions").glob("M*/change.json")),
         "actual_model_task_edits": sum(1 for p in (root / "versions").glob("T-by-*/change.json")),
         "task_default_updated_in_run": task_selection != task.id,
         "repository_default_agent_deployed": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute", "evaluate"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--split", choices=["learning", "final"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "execute":
        asyncio.run(execute(args.output))
    else:
        cases = [c for c in json.loads((args.output / "cases.sealed.json").read_text()) if c["split"] == args.split]
        print(json.dumps(asyncio.run(evaluate(args.source, cases)), ensure_ascii=False))
