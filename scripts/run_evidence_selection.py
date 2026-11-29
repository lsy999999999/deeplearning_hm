"""Bounded live semantic selection with exact citations and a separate critic.

Legacy QA/extraction replies are frozen. Only new subset/criticism calls use
the provider. No references are passed to either model invocation.
"""
import argparse
import asyncio
import getpass
import json
from pathlib import Path

from openai import AsyncOpenAI
from run_upstream_diagnosis import ROOT, BudgetClient, Context, digest, dump, grade, load_module

PARENT = ROOT / "results/conservative-repair-20261129"
UPSTREAM = ROOT / "results/upstream-diagnosis-20261129"
TEMPLATE = ROOT / "repairs/evidence_person_selection.py"
MODULE = "middleware/answer_normalizer.py"


def build_source(base, template):
    old = "async def before_final(answer: str, ctx):"
    if base.count(old) != 1:
        raise ValueError("Expected the pinned E native hook exactly once")
    return base.replace(old, "async def _before_final_without_person_selection(answer: str, ctx):", 1) + "\n\n" + template


def check_parent():
    for root in [PARENT, UPSTREAM]:
        for name, sha in json.loads((root / "MANIFEST.sha256.json").read_text()).items():
            if digest((root / name).read_bytes()) != sha:
                raise ValueError("Prior evidence changed: " + str(root / name))


def prepare(output, recovered):
    check_parent()
    output.mkdir(parents=True, exist_ok=False)
    records = json.loads((PARENT / "recorded-inputs.json").read_text())
    previous = {r["task_id"]: r for r in json.loads((PARENT / "recorded-results.json").read_text())}
    cases = []
    for record in records:
        task = record["task"]
        cases.append({"id": task["task_id"], "group": "recorded_16", "mode": "native_hook_with_frozen_legacy_replies",
                      "task": task, "draft": record["draft"], "legacy_replies": record["side_calls"],
                      "B": previous[task["task_id"]]["B"]["output"], "E": previous[task["task_id"]]["E"]["output"]})
    evidence = json.loads(recovered.read_text())
    from public_evidence import digest as public_digest
    if not evidence["context_hash_match"] or public_digest(evidence["prompt"]) not in evidence["context_hash_receipt"]:
        raise ValueError("Recovered context does not match the published old receipt")
    from flashrsi.benchmarks.hotpotqa import HotpotQA
    native_task = HotpotQA._task_from_row(evidence["row"], "validation")
    if native_task.question != evidence["prompt"]:
        raise ValueError("Recovered task rendering differs")
    # Bind the actual output to its exact historical candidate receipt, not a
    # diagnosis narrative or an output borrowed from another candidate.
    source = ROOT / evidence["record_source"]
    if digest(source.read_bytes()) != evidence["source_record_sha256"]:
        raise ValueError("Historical output source changed")
    historical = json.loads(source.read_text())["diagnostic_evidence"][0]["data"]["groups"][0]["report"]
    observed = next(r for r in historical["variants"][0]["cases"] if r["id"] == native_task.task_id + "::final-boundary")
    if observed["output"] != evidence["recorded_output"] or observed["events"][0]["evidence"]["context"] != evidence["context_hash_receipt"]:
        raise ValueError("Historical boundary binding differs")
    old_module = load_module((UPSTREAM / "source/original.py").resolve())
    context, question = old_module._split_question(native_task.question)
    task = {"task_id": native_task.task_id, "prompt": native_task.question, "context": context,
            "question": question, "expected": native_task.ground_truth,
            "source": "published_continuous_study_actual_boundary_context_hash_matched"}
    cases.append({"id": task["task_id"], "group": "newly_recovered_actual_boundary", "mode": "selector_boundary",
                  "task": task, "draft": evidence["recorded_output"], "legacy_replies": []})
    for control in json.loads((PARENT / "constructed-controls.json").read_text()):
        task = {**control, "prompt": "Context:\n" + control["context"] + "\n\nQuestion:\n" + control["question"]}
        cases.append({"id": task["task_id"], "group": "previous_constructed_16", "mode": "selector_boundary",
                      "task": task, "draft": control["draft"], "legacy_replies": []})
    question = "Who directed Silver Harbor?"
    context = "Mira Stone and Owen Reed attended the screening of Silver Harbor."
    task = {"task_id": "unknown-role", "question": question, "context": context,
            "prompt": "Context:\n" + context + "\n\nQuestion:\n" + question,
            "expected": "Mira Stone and Owen Reed", "source": "constructed_preservation_policy_not_QA_gold"}
    cases.append({"id": task["task_id"], "group": "unknown_safety_control", "mode": "selector_boundary",
                  "task": task, "draft": task["expected"], "legacy_replies": []})
    dump(output / "cases.sealed.json", cases)
    dump(output / "recovered-provenance.json", evidence)
    source = build_source((PARENT / "candidate" / MODULE).read_text(), TEMPLATE.read_text())
    candidate = output / "candidate" / MODULE
    candidate.parent.mkdir(parents=True)
    candidate.write_text(source)
    dump(output / "freeze.json", {
        "files": {str(p.relative_to(output)): digest(p.read_bytes()) for p in output.rglob("*") if p.is_file()},
        "driver_sha256": digest(Path(__file__).read_bytes()), "template_sha256": digest(TEMPLATE.read_bytes()),
        "legacy_driver_sha256": digest((ROOT / "scripts/run_upstream_diagnosis.py").read_bytes()),
        "protocol": {"target_model": "DeepSeek-V4-Flash", "max_requests": 28, "max_reported_tokens": 45000,
                     "max_reserved_bytes_plus_output": 360000, "temperature": 0, "thinking": "disabled", "retries": 0},
        "acceptance": "No loss of a B-correct or E-correct case in either the actual or constructed groups. "
                      "Original synthetic single-person regression must be corrected. Unknown must preserve. "
                      "All expected labels are scoring-only. No tuning/retry after viewing outcomes.",
        "author": "Codex maintenance; semantic proposal/criticism are model calls, not autonomous Meta code repair",
        "scope": "Development component experiment. Original QA/side replies reused; recovered new case is a pure boundary. "
                 "One question occurs in original and paraphrase. No new full-agent QA rollout or independent heldout claim."})


def verify(output):
    check_parent()
    freeze = json.loads((output / "freeze.json").read_text())
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"] or digest(TEMPLATE.read_bytes()) != freeze["template_sha256"]:
        raise ValueError("Frozen selection implementation changed")
    if digest((ROOT / "scripts/run_upstream_diagnosis.py").read_bytes()) != freeze["legacy_driver_sha256"]:
        raise ValueError("Legacy replay changed")
    for name, sha in freeze["files"].items():
        if digest((output / name).read_bytes()) != sha:
            raise ValueError("Frozen input changed: " + name)
    return freeze


class RoutedContext(Context):
    def __init__(self, task, legacy_replies, semantic_api):
        super().__init__(task, replies=legacy_replies)
        self.semantic_api = semantic_api

    async def side_text(self, prompt, *, purpose, max_tokens):
        if purpose not in {"person_subset_proposal", "person_subset_verification"}:
            return await super().side_text(prompt, purpose=purpose, max_tokens=max_tokens)
        answer = await self.semantic_api.call(purpose + "-" + self.task["task_id"], [{"role": "user", "content": prompt}], max_tokens)
        self.calls.append({"key": digest({"prompt": prompt, "purpose": purpose, "max_tokens": max_tokens}),
                           "prompt": prompt, "purpose": purpose, "max_tokens": max_tokens, "answer": answer})
        return answer


async def evaluate_case(module, case, ctx):
    task = case["task"]
    if case["mode"] == "native_hook_with_frozen_legacy_replies":
        result = await module.before_final(case["draft"], ctx)
        return result["answer"] if result and result.get("action") == "replace" else case["draft"]
    pre = module._deterministic_rescues(task["context"], task["question"], case["draft"]) or case["draft"]
    selected = await module._select_evidence_supported_people(pre, task["context"], task["question"], ctx)
    return selected or pre


def summarize(rows):
    groups = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        subset = [r for r in rows if r["group"] == group]
        regressions = [r["task_id"] for r in subset if r["F"]["exact_match"] < max(r["B"]["exact_match"], r["E"]["exact_match"])]
        groups[group] = {"n": len(subset), **{name+"_correct": sum(r[name]["exact_match"] for r in subset) for name in ["B", "E", "F"]},
                         "regressions_vs_either_baseline": regressions,
                         "improvements_vs_E": [r["task_id"] for r in subset if r["F"]["exact_match"] > r["E"]["exact_match"]]}
    accepted = not any(g["regressions_vs_either_baseline"] for g in groups.values())
    accepted = accepted and next(r for r in rows if r["task_id"] == "constructed-12")["F"]["exact_match"] == 1
    return {"groups": groups, "finite_development_gate_passed": bool(accepted),
            "automatic_default_deployment": False,
            "semantic_review_is_fallible": True, "same_model_family_separate_contexts": True,
            "full_agent_QA_executed": False}


async def execute(output):
    freeze = verify(output)
    dump(output / "STARTED.json", {"scope": freeze["scope"]})
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=90)
    api = BudgetClient(client, output, freeze["protocol"])
    rows = []
    module = load_module((output / "candidate" / MODULE).resolve())
    b_module = load_module((UPSTREAM / "source/original.py").resolve())
    e_module = load_module((PARENT / "candidate" / MODULE).resolve())
    for case in json.loads((output / "cases.sealed.json").read_text()):
        task = case["task"]
        b, e = case.get("B"), case.get("E")
        if b is None:
            b = b_module._deterministic_rescues(task["context"], task["question"], case["draft"]) or case["draft"]
            e = e_module._deterministic_rescues(task["context"], task["question"], case["draft"]) or case["draft"]
        ctx = RoutedContext(task, case["legacy_replies"], api)
        answer = await evaluate_case(module, case, ctx)
        row = {"task_id": case["id"], "group": case["group"], "mode": case["mode"],
               "B_output": b, "E_output": e, "F_output": answer,
               "B": grade(b, task), "E": grade(e, task), "F": grade(answer, task),
               "calls": ctx.calls, "events": ctx.trace.events}
        # Save immediately. Failed/budget-limited calls are never silently retried.
        dump(output / f"observed/{case['id']}.json", row)
        rows.append(row)
        print(case["id"], row["F"]["exact_match"], "calls", api.calls, flush=True)
    result = {**summarize(rows), "api_requests": api.calls, "reported_tokens": api.tokens,
              "reserved_bytes_plus_output": api.reserved}
    dump(output / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


async def replay(output):
    verify(output)
    module = load_module((output / "candidate" / MODULE).resolve())
    rows = []
    for case in json.loads((output / "cases.sealed.json").read_text()):
        recorded = json.loads((output / f"observed/{case['id']}.json").read_text())
        for _ in range(2):
            ctx = Context(case["task"], replies=recorded["calls"])
            answer = await evaluate_case(module, case, ctx)
            if answer != recorded["F_output"] or ctx.calls != recorded["calls"] or ctx.trace.events != recorded["events"]:
                raise ValueError("Recorded semantic replay differs: " + case["id"])
        rows.append(recorded)
    summary = json.loads((output / "summary.json").read_text())
    if any(summary[k] != v for k, v in summarize(rows).items()):
        raise ValueError("Acceptance reconstruction differs")
    return {"api_requests": 0, "cases_replayed_twice": len(rows), "acceptance_reconstructed": True,
            "source_sha256": digest((output / "candidate" / MODULE).read_bytes())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute", "replay"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recovered", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.recovered)
    elif args.action == "execute":
        asyncio.run(execute(args.output))
    else:
        checked = asyncio.run(replay(args.output))
        if args.validation:
            dump(args.validation, checked)
        print(json.dumps(checked))
