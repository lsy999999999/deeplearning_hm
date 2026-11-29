"""Explicit post-disclosure development follow-up; preserves the first run.

The focal task was held out in phase 1 and is now learning material. Two
new question paraphrases are frozen before repair and executed after selection.
Both phases together retain the originally announced <=30-request budget.
"""
import argparse
import asyncio
import getpass
import json
from pathlib import Path

from openai import AsyncOpenAI
from run_upstream_diagnosis import (
    BudgetClient, MODULE, NODES, RecursiveCARSI, _diagnostic, apply_edits, audit,
    check_freeze, comparison, decode, digest, dump, evidence, grade, run_boundary,
)

FOCAL = "5abef05f5542993fe9a41dab"


def prepare(parent):
    freeze = check_freeze(parent)
    root = parent / "followup"
    root.mkdir(exist_ok=False)
    tasks = json.loads((parent / "tasks.sealed.json").read_text())
    by_id = {t["task_id"]: t for t in tasks}
    new_tasks = []
    for tid, question in [
        (FOCAL, "Who are the lead actors of the film that was remade as Beautiful Accident?"),
        ("5abc03025542993f40c73c47", "Which two actors co-starred alongside the Baby Cow Productions co-founder in the 2003 British comedy?"),
    ]:
        task = {**by_id[tid], "task_id": tid + "-paraphrase", "original_task_id": tid,
                "question": question, "role": "new_paraphrase", "source": "researcher_question_paraphrase_of_pinned_dev"}
        task.pop("archived_draft", None)
        task["prompt"] = "Answer the multi-hop question using the supplied Wikipedia context. Return only the short answer.\n\nContext:\n" + task["context"] + "\n\nQuestion:\n" + question
        new_tasks.append(task)
    dump(root / "paraphrases.sealed.json", new_tasks)
    # Exact source excerpts; remaining full source is unchanged and public.
    lines = (parent / "source/original.py").read_text().splitlines(True)
    snippets = [{"start_line": start, "end_line": end, "source": "".join(lines[start-1:end])}
                for start, end in [(155, 166), (887, 910), (1319, 1326), (1376, 1389)]]
    dump(root / "source-excerpts.json", snippets)
    used = json.loads((parent / "summary.json").read_text())
    protocol = freeze["protocol"]
    dump(root / "freeze.json", {
        "parent_freeze_sha256": digest((parent / "freeze.json").read_bytes()),
        "parent_summary_sha256": digest((parent / "summary.json").read_bytes()),
        "parent_diagnosis_sha256": digest((parent / "diagnosis.evaluated.json").read_bytes()),
        "focal_task_promoted_from_heldout_to_learning": FOCAL,
        "role": "posthoc_development_followup_not_initial_blind_success",
        "driver_sha256": digest(Path(__file__).read_bytes()),
        "files": {p.name: digest(p.read_bytes()) for p in root.glob("*.json")},
        "remaining_protocol": {**protocol,
            "max_requests": protocol["max_requests"] - used["calls"],
            "max_reported_tokens": protocol["max_reported_tokens"] - used["reported_total_tokens"],
            "max_reserved_bytes_plus_output": protocol["max_reserved_bytes_plus_output"] - used["reserved_bytes_plus_output"]},
        "new_checks": "2 newly written question variants; same contexts/entities, no claim of new independent corpus"})


def verify(parent):
    check_freeze(parent)
    root = parent / "followup"
    freeze = json.loads((root / "freeze.json").read_text())
    for name, key in [("freeze.json", "parent_freeze_sha256"), ("summary.json", "parent_summary_sha256"), ("diagnosis.evaluated.json", "parent_diagnosis_sha256")]:
        if digest((parent / name).read_bytes()) != freeze[key]:
            raise ValueError("Earlier experiment changed")
    for name, value in freeze["files"].items():
        if digest((root / name).read_bytes()) != value:
            raise ValueError("Follow-up frozen input changed")
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"]:
        raise ValueError("Follow-up driver changed")
    return freeze


async def execute(parent):
    freeze = verify(parent)
    root = parent / "followup"
    dump(root / "STARTED.json", {"stage": "post-disclosure development"})
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=120)
    api = BudgetClient(client, root, freeze["remaining_protocol"])
    tasks = json.loads((parent / "tasks.sealed.json").read_text())
    observed = {t["task_id"]: json.loads((parent / f"observed/{t['task_id']}.json").read_text()) for t in tasks}
    learning = [t for t in tasks if t["role"] == "learning" or t["task_id"] == FOCAL]
    remaining = [t for t in tasks if t not in learning]
    parent_freeze = json.loads((parent / "freeze.json").read_text())
    facts = evidence(learning, observed, parent_freeze["upstream_candidate_id"])
    snippets = json.loads((root / "source-excerpts.json").read_text())
    text = await api.call("diagnosis", [{"role": "system", "content":
        "Diagnose current observations of genuine self-written upstream code. JSON only. " + _diagnostic.STRICT_INSTRUCTION +
        "\nReturn issues and interventions. Issue fields: path, kind, claim, repair, verification, evidence_task_ids, observations, intervention_indices. "
        "Request fields: case_id, disable, predicted_output, claim, falsified_if. "
        "side_extract disables the recorded side-model result; first_name disables _first_name_in_conjunction only. "
        "Do not treat an alias-only exact-match loss as a demonstrated semantic error."},
        {"role": "user", "content": json.dumps({"source_excerpts": snippets, "evidence": facts}, ensure_ascii=False)}], 3500)
    dump(root / "diagnosis.raw.json", {"text": text})
    diagnosis = RecursiveCARSI._diagnosis(json.dumps(decode(text)), facts)
    original_path = (parent / "source/original.py").resolve()
    report = await audit(original_path, learning, observed, diagnosis["interventions"])
    supported, rejected = _diagnostic.repair_gate(diagnosis, facts, {"groups": [{"module_path": MODULE, "status": "executed", "report": report}]})
    dump(root / "diagnosis.evaluated.json", {"diagnosis": diagnosis, "audit": report, "supported": supported, "rejected": rejected})
    outcome = {"attempted": False, "accepted": False}
    if supported:
        text = await api.call("repair", [{"role": "system", "content":
            'Return JSON {"reason": "mechanism and repair explanation", "edits": [{"old": "unique exact source substring", "new": "replacement"}]}. '
            "Make a minimal general repair to the demonstrated loss. Preserve useful unrelated normalization. "
            "No entity names/answers or special task IDs as lookup rules. No changes to side_text prompts/calls or imports. "
            "Keep original function signatures; edit the supplied exact source excerpts. Do not disable the whole middleware. "
            "A who question can request several people; prefer preserving evidence unless uniqueness is actually established. One attempt only."},
            {"role": "user", "content": json.dumps({"source_excerpts": snippets, "supported": supported,
                "observations": {"before": facts["before"], "after": facts["after"]}, "predictions": report["hypotheses"]}, ensure_ascii=False)}], 3500)
        dump(root / "repair.raw.json", {"text": text})
        outcome["attempted"] = True
        try:
            repair = decode(text)
            original = original_path.read_text()
            changed = apply_edits(original, repair)
            repaired_path = (root / "repaired.py").resolve()
            repaired_path.write_text(changed)
            repaired_learning = await audit(repaired_path, learning, observed)
            local = comparison(report, repaired_learning)
            accepted = bool(local["valid"] and local["after_score"] > local["before_score"] and not local["regressions"])
            outcome.update(accepted=accepted, reason=repair["reason"], learning_comparison=local,
                           original_source_sha256=digest(original.encode()), repaired_source_sha256=digest(changed.encode()), learning_D=repaired_learning)
            dump(root / "repair.selection.json", {k: v for k, v in outcome.items() if k != "learning_D"})
            # This second group's source questions had already been probed; never
            # describe them as an independent natural sample or sealed test.
            b = await audit(original_path, remaining, observed)
            d = await audit(repaired_path, remaining, observed)
            outcome.update(remaining_comparison=comparison(b, d), remaining_B=b, remaining_D=d)
            import difflib
            (root / "repair.diff").write_text("".join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True), fromfile="B/"+MODULE, tofile="D/"+MODULE)))
            instructions = json.loads((parent / "initial-instructions.json").read_text())
            probes = []
            for task in json.loads((root / "paraphrases.sealed.json").read_text()):
                draft = await api.call("new-draft-"+task["task_id"], [{"role": "system", "content": instructions["system"]+"\n\n"+instructions["skill"]}, {"role": "user", "content": task["prompt"]}], 512)
                baseline = await run_boundary(original_path, task, draft, api=api)
                repaired = await run_boundary(repaired_path, task, draft, replies=baseline["side_calls"])
                probes.append({"task_id": task["task_id"], "draft": draft, "B_boundary": baseline, "D_boundary": repaired,
                               "A": grade(draft, task), "B": grade(baseline["output"], task), "D": grade(repaired["output"], task)})
                print("new-question",task["task_id"],probes[-1]["B"]["exact_match"],"->",probes[-1]["D"]["exact_match"],flush=True)
            dump(root / "new-question-checks.json", probes)
        except (ValueError, TypeError, SyntaxError, KeyError) as error:
            outcome["error"] = str(error)
    dump(root / "repair.evaluated.json", outcome)
    earlier = json.loads((parent / "summary.json").read_text())
    dump(root / "summary.json", {"role": freeze["role"], "learning": len(learning), "remaining": len(remaining),
        "supported_issue_count": len(supported), "repair_attempted": outcome["attempted"], "repair_accepted": outcome["accepted"],
        "calls": api.calls, "reported_total_tokens": api.tokens, "reserved_bytes_plus_output": api.reserved,
        "combined_calls": earlier["calls"]+api.calls, "combined_reported_tokens": earlier["reported_total_tokens"]+api.tokens,
        "combined_reserved_bytes_plus_output": earlier["reserved_bytes_plus_output"]+api.reserved})
    verify(parent)
    await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.parent)
    else:
        asyncio.run(execute(args.parent))
