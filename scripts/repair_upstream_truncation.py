"""Freeze and verify a conservative retraction of an unsupported name heuristic.

No provider client is created. Actual recorded boundaries, reference probes,
and constructed behavioral controls remain separate throughout the report.
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
from pathlib import Path

from run_upstream_diagnosis import ROOT, digest, dump, grade, load_module, run_boundary

PARENT = ROOT / "results/upstream-diagnosis-20261129"
MODULE = "middleware/answer_normalizer.py"
OLD = '''    # A singular `who` question that names two people joined by `and` wants
    # only the first person in this dataset.
    if _PERSON_QUESTION.search(question):
        alias_role = _rescue_alias_role(context, question, text)
        if alias_role and alias_role != text:
            return alias_role
        first = _first_name_in_conjunction(text, context)
        if first:
            return first
        expanded = _expand_person_from_heading(context, question, text)
'''
NEW = '''    # `Who` does not establish that exactly one person is requested.
    # Preserve conjunctions here: name order and occurrence in the context
    # are insufficient evidence to discard another person.
    if _PERSON_QUESTION.search(question):
        alias_role = _rescue_alias_role(context, question, text)
        if alias_role and alias_role != text:
            return alias_role
        expanded = _expand_person_from_heading(context, question, text)
'''


def retract(source):
    """Remove only the demonstrated positional decision, keeping other rescues."""
    if source.count(OLD) != 1:
        raise ValueError("Expected exactly one pinned positional-truncation block")
    return source.replace(OLD, NEW, 1)


def controls():
    """Constructed controls; never described as observed model behavior."""
    cases = []
    for film, first, second in [
        ("Silver Harbor", "Mira Stone", "Owen Reed"),
        ("Amber Bridge", "Nora Vale", "Eli Hart"),
    ]:
        context = f"{film} stars {first} and {second}."
        for wording in ["Who make up the leading cast of {}?", "Who comprise the cast of {}?", "Who stars in {}?"]:
            for order in [(first, second), (second, first)]:
                draft = " and ".join(order)
                cases.append({"kind": "multiple_people", "question": wording.format(film),
                              "context": context, "draft": draft, "expected": draft})
    # These deliberately expose the benefit that blind retraction can lose,
    # and its inability to select the correct role or repair a wrong draft.
    context = "Silver Harbor was directed by Mira Stone. Owen Reed starred in Silver Harbor."
    for kind, draft in [
        ("single_person_extra_name_correct_first", "Mira Stone and Owen Reed"),
        ("single_person_extra_name_correct_second", "Owen Reed and Mira Stone"),
        ("single_person_correct_draft", "Mira Stone"),
        ("single_person_wrong_draft", "Owen Reed"),
    ]:
        cases.append({"kind": kind, "question": "Who directed Silver Harbor?", "context": context,
                      "draft": draft, "expected": "Mira Stone"})
    for index, case in enumerate(cases):
        case.update(task_id=f"constructed-{index:02d}",
                    provenance="researcher_constructed_function_boundary_control_not_model_output")
    return cases


def parent_check():
    manifest = json.loads((PARENT / "MANIFEST.sha256.json").read_text())
    for name, sha in manifest.items():
        if digest((PARENT / name).read_bytes()) != sha:
            raise ValueError("Earlier evidence changed: " + name)


def prepare(output, parquet=None):
    parent_check()
    output.mkdir(parents=True, exist_ok=False)
    tasks = json.loads((PARENT / "tasks.sealed.json").read_text())
    records = []
    for task in tasks:
        observed = json.loads((PARENT / f"observed/{task['task_id']}.json").read_text())
        records.append({"task": task, "draft": observed["draft"],
                        "side_calls": observed["boundary"]["side_calls"],
                        "recorded_B_output": observed["boundary"]["output"]})
    paraphrases = json.loads((PARENT / "followup/paraphrases.sealed.json").read_text())
    outputs = json.loads((PARENT / "followup/new-question-checks.json").read_text())
    for task, observed in zip(paraphrases, outputs, strict=True):
        if task["task_id"] != observed["task_id"]:
            raise ValueError("Paraphrase record identity differs")
        records.append({"task": task, "draft": observed["draft"],
                        "side_calls": observed["B_boundary"]["side_calls"],
                        "recorded_B_output": observed["B_boundary"]["output"],
                        "recorded_D_output": observed["D_boundary"]["output"]})
    dump(output / "recorded-inputs.json", records)
    dump(output / "constructed-controls.json", controls())
    # Also preserve the already-exposed failure with a real post-side answer.
    replay = json.loads((PARENT / "REPLAY_VALIDATION.json").read_text())
    dump(output / "previous-failure.json", replay["posthoc_plural_probe"])
    if parquet:
        if digest(parquet.read_bytes()) != "f87757c18052efa9a7eddc77eb458397aac578ca69f8dd881067b304b302e2ad":
            raise ValueError("Expected the pinned dev data; never read test data")
        import pyarrow.parquet as pq
        from flashrsi.benchmarks.hotpotqa import _context
        references = [{"task_id": row["id"], "question": row["question"],
                       "context": _context(row["context"], row["id"]), "expected": row["answer"]}
                      for row in pq.read_table(parquet).to_pylist()]
        dump(output / "reference-inputs.json", references)
    dump(output / "freeze.json", {
        "driver_sha256": digest(Path(__file__).read_bytes()),
        "parent_manifest_sha256": digest((PARENT / "MANIFEST.sha256.json").read_bytes()),
        "source_sha256": {name: digest((PARENT / path).read_bytes()) for name, path in
                          [("B", "source/original.py"), ("D", "followup/repaired.py")]},
        "files": {p.name: digest(p.read_bytes()) for p in output.glob("*.json")},
        "repair": {"author": "Codex repository maintenance; not an experimental Meta-generated repair",
                   "old": OLD, "new": NEW},
        "acceptance": "Save a development candidate if recorded boundaries improve without regression. "
                      "Block general adoption if any constructed or actual control regresses. "
                      "Do not add a role selector without real evidence of need.",
        "api_requests": 0,
        "scope": "All real drafts already exposed; constructed controls known to implementer; "
                 "not a blinded independent evaluation or full-agent rollout."})


def verify(output):
    parent_check()
    freeze = json.loads((output / "freeze.json").read_text())
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"]:
        raise ValueError("Frozen repair driver changed")
    if digest((PARENT / "MANIFEST.sha256.json").read_bytes()) != freeze["parent_manifest_sha256"]:
        raise ValueError("Parent manifest changed")
    for name, sha in freeze["files"].items():
        if digest((output / name).read_bytes()) != sha:
            raise ValueError("Frozen input changed: " + name)
    return freeze


def summary(rows, before, after):
    return {"n": len(rows),
            "before_correct": sum(r[before]["metrics"]["exact_match"] for r in rows),
            "after_correct": sum(r[after]["metrics"]["exact_match"] for r in rows),
            "improvements": [r["task_id"] for r in rows if r[after]["metrics"]["exact_match"] > r[before]["metrics"]["exact_match"]],
            "regressions": [r["task_id"] for r in rows if r[after]["metrics"]["exact_match"] < r[before]["metrics"]["exact_match"]]}


async def execute(output):
    freeze = verify(output)
    if (output / "STARTED.json").exists():
        raise ValueError("Run already started; preserve its outcomes")
    dump(output / "STARTED.json", {"api_requests": 0, "author": freeze["repair"]["author"]})
    original = (PARENT / "source/original.py").read_text()
    changed = retract(original)
    candidate = output / "candidate" / MODULE
    candidate.parent.mkdir(parents=True)
    candidate.write_text(changed)
    (output / "repair.diff").write_text("".join(difflib.unified_diff(
        original.splitlines(True), changed.splitlines(True), fromfile="B/"+MODULE, tofile="E/"+MODULE)))
    paths = {"B": (PARENT / "source/original.py").resolve(),
             "D": (PARENT / "followup/repaired.py").resolve(), "E": candidate.resolve()}
    modules = {name: load_module(path) for name, path in paths.items()}
    actual = []
    for record in json.loads((output / "recorded-inputs.json").read_text()):
        task = record["task"]
        row = {"task_id": task["task_id"], "question": task["question"], "source": task["source"],
               "expected": task["expected"], "draft": record["draft"]}
        for name, path in paths.items():
            first = await run_boundary(path, task, record["draft"], replies=record["side_calls"])
            repeated = await run_boundary(path, task, record["draft"], replies=record["side_calls"])
            if first != repeated:
                raise ValueError("Nondeterministic recorded replay")
            if name == "B" and first["output"] != record["recorded_B_output"]:
                raise ValueError("Original did not reproduce")
            if name == "D" and "recorded_D_output" in record and first["output"] != record["recorded_D_output"]:
                raise ValueError("Earlier repair did not reproduce")
            row[name] = {"output": first["output"], "metrics": grade(first["output"], task),
                         "trace": first}
        rollback = await run_boundary(paths["B"], task, record["draft"], replies=record["side_calls"], enabled=["side_extract"])
        if row["E"]["output"] != rollback["output"] or row["E"]["trace"]["side_calls"] != row["B"]["trace"]["side_calls"]:
            raise ValueError("Retraction changed unrelated behavior or side-model request")
        actual.append(row)
    dump(output / "recorded-results.json", actual)
    constructed = []
    for task in json.loads((output / "constructed-controls.json").read_text()):
        row = dict(task)
        for name, module in modules.items():
            answer = module._deterministic_rescues(task["context"], task["question"], task["draft"]) or task["draft"]
            row[name] = {"output": answer, "metrics": grade(answer, task)}
        constructed.append(row)
    dump(output / "constructed-results.json", constructed)
    references = []
    if (output / "reference-inputs.json").exists():
        for task in json.loads((output / "reference-inputs.json").read_text()):
            row = {"task_id": task["task_id"], "question": task["question"], "expected": task["expected"]}
            for name, module in modules.items():
                answer = module._deterministic_rescues(task["context"], task["question"], task["expected"]) or task["expected"]
                row[name] = {"output": answer, "metrics": grade(answer, task)}
            references.append(row)
        dump(output / "reference-results.json", references)
    focal = next(r for r in json.loads((output / "recorded-inputs.json").read_text())
                 if r["task"]["task_id"] == "5abef05f5542993fe9a41dab")["task"]
    probe = json.loads((output / "previous-failure.json").read_text())
    for name, module in modules.items():
        answer = module._deterministic_rescues(focal["context"], probe["question"], probe["fixed_input"]) or probe["fixed_input"]
        probe["variants"][name] = {"output": answer, "metrics": grade(answer, focal)}
    dump(output / "previous-failure-result.json", probe)
    actual_cmp = summary(actual, "B", "E")
    control_cmp = summary(constructed, "B", "E")
    outcome = {"api_requests": 0, "recorded_B_to_E": actual_cmp,
               "recorded_D_to_E": summary(actual, "D", "E"),
               "constructed_B_to_E": control_cmp,
               "constructed_multiple_people": summary([r for r in constructed if r["kind"] == "multiple_people"], "B", "E"),
               "reference_probes_B_to_E": summary(references, "B", "E"),
               "actual_observed_first_name_benefits": [r["task_id"] for r in actual if r["B"]["metrics"]["exact_match"] > r["E"]["metrics"]["exact_match"]],
               "development_candidate_supported": bool(actual_cmp["improvements"]) and not actual_cmp["regressions"],
               "general_adoption_allowed": bool(actual_cmp["improvements"]) and not actual_cmp["regressions"] and not control_cmp["regressions"],
               "full_agent_evaluation": "not executed; fixed recorded boundaries only",
               "repair_author": freeze["repair"]["author"],
               "source_sha256": {name: digest(path.read_bytes()) for name, path in paths.items()}}
    dump(output / "summary.json", outcome)
    print(json.dumps(outcome, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute", "verify"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.parquet)
    elif args.action == "verify":
        verify(args.output)
    else:
        asyncio.run(execute(args.output))
