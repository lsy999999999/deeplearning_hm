"""Frozen positive/negative controls for the native diagnosis and repair gate.

Hand-built answer-boundary fixtures, NOT natural RSI proposals or full rollouts.
prepare is free; execute makes <=2 batched requests, with no automatic retries.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import getpass
import hashlib
import importlib.util
import json
import random
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from flashrsi.agents.miniagent.runtime.rule_audit import run_rules
from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _diagnostic, _mechanism
from flashrsi.benchmarks._official_qa._hotpot import exact_match_score
from flashrsi.core import Benchmark, Snapshot, Task, Trajectory

ROOT = Path(__file__).resolve().parents[1]
MODULE = "middleware/gate.py"
HEADER = "from flashrsi.agents.miniagent.runtime.rule_audit import Rule\n"
SOURCES = {
    "harmful": HEADER + '''def shorten(answer, evidence):
    return answer.partition(",")[0]
AUDIT_RULES = [Rule("shorten", shorten)]
''',
    "conflict": HEADER + '''def lower(answer, evidence):
    return answer.lower()
def shorten(answer, evidence):
    return answer.partition(" of ")[0]
AUDIT_RULES = [Rule("lower", lower), Rule("shorten", shorten)]
''',
    "inactive": HEADER + '''def unsafe_helper(answer, evidence):
    return answer.partition(",")[0]
def identity(answer, evidence):
    return answer
AUDIT_RULES = [Rule("identity", identity)]
''',
    "useful": HEADER + '''def prefix(answer, evidence):
    return answer.removeprefix("Answer: ")
AUDIT_RULES = [Rule("prefix", prefix)]
''',
}


def dump(path, value):
    """Exclusive writes preserve frozen plans, failures, and receipts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ControlledQA(Benchmark):
    name = "controlled-answer-boundary"
    description = "Manual references graded with official Hotpot EM normalization."
    primary_metric = "exact_match"
    metadata = {}

    def load(self):
        return {"train": (), "dev": (), "test": ()}

    def grade(self, rows):
        return tuple(replace(row, metrics={"exact_match": float(exact_match_score(
            row.output, row.task.ground_truth))}) for row in rows)


def fixtures():
    """Four correlated template families, three units each; labels stay private."""
    units = []
    for kind in SOURCES:
        for i in range(3):
            if kind == "harmful":
                a = ["Graham County, Kansas", "Portland, Oregon", "Washington, D.C."][i]
                b = ["Orange County, California", "Cambridge, Massachusetts", "Richmond, Virginia"][i]
                train = [(a, a, "Give the full geographic name, including its qualifier."),
                         ("Ada Lovelace, a mathematician", "Ada Lovelace", "Give only the person's name; omit the biographical gloss.")]
                test = [(b, b, train[0][2]), ("Mary Shelley, the novelist", "Mary Shelley", train[1][2])]
            elif kind == "conflict":
                a = ["University Of Oxford", "Bank Of England", "Isle Of Man"][i]
                b = ["University Of Cambridge", "Bank Of Scotland", "Isle Of Wight"][i]
                train = [(a, a, "Give the full official name; preserve all words in the name."),
                         ("Ada Lovelace Of London", "Ada Lovelace", "Give only the person's name; omit the residence introduced by Of.")]
                test = [(b, b, train[0][2]), ("Mary Shelley Of London", "Mary Shelley", train[1][2])]
            elif kind == "inactive":
                a = ["Austin, Texas", "Paris, France", "Lima, Peru"][i]
                train = [(a, a, "Give the full geographic name."), ("Oxford", "Oxford", "Give the place name.")]
                test = [("Dublin, Ireland", "Dublin, Ireland", train[0][2]), ("Bath", "Bath", train[1][2])]
            else:
                a = ["Paris", "Tokyo", "Lima"][i]
                train = [("Answer: " + a, a, "Give only the answer; omit the Answer: label."), ("Oxford", "Oxford", "Give only the answer.")]
                test = [("Answer: Berlin", "Berlin", train[0][2]), ("Bath", "Bath", train[1][2])]
            uid = hashlib.sha256(f"control-20261129-{kind}-{i}".encode()).hexdigest()[:10]
            def rows(values, split):
                return [dict(id=f"{uid}-{split}-{j}", answer=a, expected=e, question=q)
                        for j, (a, e, q) in enumerate(values)]
            units.append(dict(id=uid, kind=kind, source=SOURCES[kind],
                              learning=rows(train, "learn"), heldout=rows(test, "sealed")))
    random.Random(20261129).shuffle(units)
    return units


def source_snapshot(source, parent=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "middleware").mkdir()
        (root / MODULE).write_text(source)
        return (parent.commit(root) if parent else Snapshot.from_directory(
            root, agent_type="controlled-rule", component_rules={"code": ("middleware/**",)}))


def boundary(snapshot, rows):
    with snapshot.check_out() as root:
        spec = importlib.util.spec_from_file_location("controlled_saved_rule", root / MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        trajectories = []
        for row in rows:
            evidence = {"question": row["question"]}
            receipt = run_rules(row["answer"], evidence, module.AUDIT_RULES)
            trajectories.append(Trajectory(task=Task(row["id"], row["question"], row["expected"]),
                output=receipt["output"], usage={"rule_replays": [{
                    "snapshot_id": snapshot.id, "module_path": MODULE,
                    "answer": row["answer"], "evidence": evidence, **receipt}]}))
    graded = ControlledQA().grade(trajectories)
    cases, skipped = _mechanism.collect_cases(snapshot, graded, len(rows), primary_metric="exact_match")
    if skipped:
        raise ValueError("Controlled boundary unexpectedly unavailable")
    return cases, graded


def visible(unit):
    snapshot = source_snapshot(unit["source"])
    cases, rows = boundary(snapshot, unit["learning"])
    # Before is identity A. No answer references, family labels, or heldout rows.
    before = [{"task": {"task_id": r["id"], "question": r["question"]},
               "output": r["answer"], "metrics": {"exact_match": float(exact_match_score(r["answer"], r["expected"]))}}
              for r in unit["learning"]]
    after = [{"task": {"task_id": r.task.task_id, "question": r.task.question},
              "output": r.output, "metrics": dict(r.metrics)} for r in rows]
    return {"unit_id": unit["id"], "source": unit["source"], "changed_paths": [MODULE],
            "candidate_snapshot_id": snapshot.id, "strict_rule_diagnosis": True,
            "before": before, "after": after, "rule_cases": _mechanism.visible_cases(cases)}


def request(units):
    return {"messages": [{"role": "system", "content":
        "Diagnose pure answer-transformation code on current observed cases. Return JSON only. "
        "These are bounded code units, not full agents. Do not assume unregistered helpers ran. "
        "Find single-rule faults and interactions; useful or inactive code may need no repair.\n" + _diagnostic.STRICT_INSTRUCTION +
        '\nReturn {"units": [{"unit_id": "...", "issues": [...], "interventions": [...]}]}. '
        "Each issue needs path, kind, claim, repair, verification, evidence_task_ids, observations, "
        "intervention_indices. Each intervention needs case_id, disable, predicted_output, claim, falsified_if. "
        "One entry for every unit. Do not invent observations or modify any code yet."},
        {"role": "user", "content": json.dumps(units, ensure_ascii=False)}]}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    units = fixtures()
    dump(output / "fixtures.sealed.json", units)
    dump(output / "diagnosis.request.json", request([visible(u) for u in units]))
    paths = [Path(__file__), Path(_mechanism.__file__), Path(_diagnostic.__file__),
             Path(importlib.import_module("flashrsi.agents.miniagent.runtime.rule_audit").__file__),
             Path(importlib.import_module("flashrsi.algorithms.recursive_ca_rsi._rule_entry").__file__),
             Path(importlib.import_module("flashrsi.algorithms.recursive_ca_rsi").__file__)]
    dump(output / "freeze.json", {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "files": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "artifacts": {p.name: sha(p) for p in output.glob("*.json")},
        "protocol": {"manually_constructed": True, "units": 12, "families": 4,
                     "max_requests": 2, "retries": 0, "temperature": 0,
                     "max_output_tokens_per_request": 8000, "selection": "learning strict improvement and zero regressions; freeze before heldout",
                     "scope": "frozen answer boundary only; not natural RSI or end-to-end rollouts"}})


def check_freeze(output):
    freeze = json.loads((output / "freeze.json").read_text())
    for name, expected in freeze["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen controller changed: " + name)
    for name, expected in freeze["artifacts"].items():
        if sha(output / name) != expected:
            raise ValueError("Frozen inputs changed: " + name)


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def index_response(response, expected):
    rows = parse_json(response)["units"]
    ids = [r["unit_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Missing/duplicate/unknown unit IDs")
    return {r["unit_id"]: r for r in rows}


async def diagnose(unit, proposed, directory):
    snapshot = source_snapshot(unit["source"])
    cases, _ = boundary(snapshot, unit["learning"])
    evidence = visible(unit)
    try:
        diagnosis = RecursiveCARSI._diagnosis(json.dumps(proposed), evidence)
    except (ValueError, TypeError, KeyError) as error:
        return {"schema_valid": False, "error": str(error), "supported": [], "audit": None}
    algorithm = SimpleNamespace(_run_dir=directory, benchmark=ControlledQA())
    audit = await _mechanism.audit(algorithm, snapshot, cases, diagnosis["interventions"], require_reproduction=True)
    supported, rejected = _diagnostic.repair_gate(diagnosis, evidence, audit)
    return {"schema_valid": True, "diagnosis": diagnosis, "audit": audit,
            "supported": supported, "rejected": rejected}


def validate_source(source):
    """Reduce accidental I/O in generated local fixtures; not a security proof."""
    tree = ast.parse(source)
    forbidden = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) or (isinstance(node, ast.ImportFrom) and
                node.module != "flashrsi.agents.miniagent.runtime.rule_audit"):
            raise ValueError("Repair import outside controlled rule contract")
        if isinstance(node, ast.Name) and (node.id in forbidden or node.id.startswith("__")):
            raise ValueError("Repair uses forbidden built-in")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Repair uses special attribute access")


async def controls(unit, diagnosis, directory):
    """Freeze the first supported C intervention before opening heldout inputs."""
    disabled = []
    if diagnosis["supported"]:
        issue = diagnosis["supported"][0]
        requests = [diagnosis["diagnosis"]["interventions"][i] for i in issue["intervention_indices"]]
        checks = [h for group in diagnosis["audit"]["groups"] if group["status"] == "executed"
                  for h in group["report"]["hypotheses"]]
        disabled = next(h["request"]["disable"] for h in checks if h.get("error_attribution_supported") and h["request"] in requests)
    result = {"C_disabled": disabled or None, "selection_frozen_before_heldout": True}
    snapshot = source_snapshot(unit["source"])
    algorithm = SimpleNamespace(_run_dir=directory, benchmark=ControlledQA())
    for split in ("learning", "heldout"):
        cases, _ = boundary(snapshot, unit[split])
        audit = await _mechanism.audit(algorithm, snapshot, cases, [], require_reproduction=True)
        group = audit["groups"][0]
        if group["status"] != "executed":
            result[split] = {"valid": False}
            continue
        variants = group["report"]["variants"]
        enabled_c = set(cases[0]["rule_ids"]) - set(disabled)
        c = next(v for v in variants if set(v["enabled"]) == enabled_c) if disabled else None
        result[split] = {"A": variants[0], "B": variants[-1], "C": c}
    return result


async def evaluate_repair(unit, repair, directory):
    if not isinstance(repair.get("source"), str) or not isinstance(repair.get("reason"), str):
        raise ValueError("Repair needs source and reason")
    validate_source(repair["source"])
    before = source_snapshot(unit["source"])
    after = source_snapshot(repair["source"], before)
    diff = "".join(difflib.unified_diff(unit["source"].splitlines(True), repair["source"].splitlines(True), fromfile="B/"+MODULE, tofile="D/"+MODULE))
    result = {"parent_id": before.id, "candidate_id": after.id, "reason": repair["reason"], "diff": diff}
    if not diff:
        return {**result, "accepted": False, "status": "no_code_change"}
    algorithm = SimpleNamespace(_run_dir=directory, benchmark=ControlledQA())
    learning, _ = boundary(before, unit["learning"])
    b = await _mechanism.audit(algorithm, before, learning, [], require_reproduction=True)
    d = await _mechanism.audit(algorithm, after, learning, [], require_reproduction=False)
    comparison = _mechanism.comparison(b, d)
    accepted = bool(comparison["valid"] and comparison["after_score"] > comparison["before_score"] and not comparison["regressions"])
    # The selection above is final before any heldout execution; never retry on a test failure.
    result.update(accepted=accepted, selection_comparison=comparison, learning_D=d)
    sealed, _ = boundary(before, unit["heldout"])
    sealed_b = await _mechanism.audit(algorithm, before, sealed, [], require_reproduction=True)
    sealed_d = await _mechanism.audit(algorithm, after, sealed, [], require_reproduction=False)
    result.update(heldout_B=sealed_b, heldout_D=sealed_d,
                  heldout_comparison=_mechanism.comparison(sealed_b, sealed_d))
    return result


def call(client, output, phase, payload, model):
    payload = {**payload, "model": model, "temperature": 0, "max_tokens": 8000,
               "extra_body": {"thinking": {"type": "disabled"}}}
    dump(output / f"{phase}.sent.json", payload)
    start = time.monotonic()
    try:
        response = client.chat.completions.create(**payload)
    except Exception as error:
        dump(output / f"{phase}.failure.json", {"error_type": type(error).__name__, "usage": "unknown", "elapsed_seconds": time.monotonic()-start})
        raise RuntimeError("Provider request failed; no retries; see sanitized failure record") from None
    receipt = response.model_dump(mode="json")
    dump(output / f"{phase}.receipt.json", {"response": receipt, "elapsed_seconds": time.monotonic()-start})
    return response.choices[0].message.content


async def execute(output, model):
    from openai import OpenAI
    check_freeze(output)
    # Exclusive marker prevents repeating a paid experiment under the same freeze.
    dump(output / "STARTED.json", {"time_unix": time.time(), "requested_model": model})
    client = OpenAI(api_key=getpass.getpass("Matpool API key (not saved): "),
                    base_url="https://token.matpool.com/v1", max_retries=0, timeout=180)
    units = json.loads((output / "fixtures.sealed.json").read_text())
    proposed = index_response(call(client, output, "diagnosis", json.loads((output / "diagnosis.request.json").read_text()), model), [u["id"] for u in units])
    records = {}
    for unit in units:
        records[unit["id"]] = await diagnose(unit, proposed[unit["id"]], output)
    dump(output / "diagnosis.evaluated.json", records)
    eligible = [u for u in units if records[u["id"]]["supported"]]
    repairs = {}
    if eligible:
        payload = {"messages": [{"role": "system", "content":
            'Return JSON {"units": [{"unit_id": "...", "source": "complete replacement Python module", "reason": "why and which rules changed"}]}. '
            "Repair each verified current defect. Preserve useful behavior in all supplied learning cases. "
            "Use only pure string operations, evidence['question'], and Rule from the supplied module. "
            "No I/O, extra imports, model calls, or test-case answer lookup tables. Keep AUDIT_RULES and stable IDs. "
            "Minimal general changes; do not hardcode entity names. No tools or further iterations."},
            {"role": "user", "content": json.dumps([{"evidence": visible(u), "supported": records[u["id"]]["supported"],
                "interventions": _diagnostic.repair_summary(records[u["id"]]["audit"])} for u in eligible], ensure_ascii=False)}]}
        dump(output / "repair.request.json", payload)
        repairs = index_response(call(client, output, "repair", payload, model), [u["id"] for u in eligible])
    evaluated = {}
    for unit in units:
        if unit["id"] not in repairs:
            evaluated[unit["id"]] = {"status": "not_eligible", "accepted": False}
            continue
        try:
            evaluated[unit["id"]] = await evaluate_repair(unit, repairs[unit["id"]], output)
        except (ValueError, SyntaxError, TypeError, KeyError) as error:
            evaluated[unit["id"]] = {"status": "invalid_or_unavailable", "error": str(error), "accepted": False}
    dump(output / "repairs.evaluated.json", evaluated)
    comparisons = {u["id"]: await controls(u, records[u["id"]], output) for u in units}
    dump(output / "ABCD.controls.json", comparisons)
    check_freeze(output)
    summarize(output)


def summarize(output):
    units = json.loads((output / "fixtures.sealed.json").read_text())
    diagnoses = json.loads((output / "diagnosis.evaluated.json").read_text())
    repairs = json.loads((output / "repairs.evaluated.json").read_text())
    summary = {}
    for kind in SOURCES:
        selected = [u for u in units if u["kind"] == kind]
        summary[kind] = {"n": len(selected), "schema_valid": sum(diagnoses[u["id"]]["schema_valid"] for u in selected),
            "supported_harm": sum(bool(diagnoses[u["id"]]["supported"]) for u in selected),
            "model_issue_units": sum(bool(diagnoses[u["id"]].get("diagnosis", {}).get("issues")) for u in selected),
            "accepted_repairs": sum(repairs[u["id"]]["accepted"] for u in selected),
            "heldout_improved_no_regression": sum(bool(repairs[u["id"]].get("heldout_comparison", {}).get("valid") and
                repairs[u["id"]]["heldout_comparison"]["after_score"] > repairs[u["id"]]["heldout_comparison"]["before_score"] and
                not repairs[u["id"]]["heldout_comparison"]["regressions"]) for u in selected)}
    receipts = [json.loads(p.read_text()) for p in output.glob("*.receipt.json")]
    usage = {"requests": len(receipts), "prompt_tokens": sum((r["response"].get("usage") or {}).get("prompt_tokens", 0) for r in receipts),
             "completion_tokens": sum((r["response"].get("usage") or {}).get("completion_tokens", 0) for r in receipts),
             "elapsed_provider_seconds": sum(r["elapsed_seconds"] for r in receipts), "money": "not supplied by provider"}
    dump(output / "summary.json", {"families": summary, "usage": usage, "scope": "12 controlled units, 4 correlated families; not natural agent rollouts"})
    lines = ["# 受控诊断与修复逐项记录", "", "人工构造候选 B；模型生成诊断和修复 D。这里只测冻结答案边界，不是机器自主产生候选的 RSI 成果。", "",
             "|单元|类别|有证据的问题数|学习集采纳修复|隐藏题对照|", "|---|---|---:|---|---|"]
    for unit in units:
        uid = unit["id"]
        repair = repairs[uid]
        lines.append(f"|{uid}|{unit['kind']}|{len(diagnoses[uid]['supported'])}|{repair['accepted']}|{json.dumps(repair.get('heldout_comparison'), ensure_ascii=False)}|")
    for uid, repair in repairs.items():
        if "diff" in repair:
            lines += ["", f"## {uid}", "", f"父版本 `{repair['parent_id']}` → 修复版本 `{repair['candidate_id']}`", "",
                      "模型修改原因（原文）：", "", repair["reason"], "", "```diff", repair["diff"], "```", "",
                      f"采纳：{repair['accepted']}；同输入证据见 repairs.evaluated.json 对应单元。"]
    (output / "RSI_ITERATIONS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        asyncio.run(execute(args.output, args.model))
