"""Verify recorded side-output interventions without new provider requests."""
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest
from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _diagnostic

spec = importlib.util.spec_from_file_location("upstream_study", Path(__file__).resolve().parents[1] / "scripts/run_upstream_diagnosis.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

SOURCE = '''def _first_name_in_conjunction(text, context):
    return text.split(" and ")[0]
async def before_final(answer, ctx):
    side = await ctx.side_text("extract", purpose="normalize", max_tokens=20)
    final = side if side else answer
    final = final.removeprefix("Answer: ")
    first = _first_name_in_conjunction(final, "")
    return {"action": "replace", "answer": first or final}
'''


def inputs(tmp_path):
    path = tmp_path / "original.py"
    path.write_text(SOURCE)
    task = {"task_id": "pair", "question": "Who co-starred?", "prompt": "Context: A and B\nQuestion: Who co-starred?", "expected": "A and B"}
    key = study.digest({"prompt": "extract", "purpose": "normalize", "max_tokens": 20})
    replies = [{"key": key, "answer": "A and B"}]
    recorded = asyncio.run(study.run_boundary(path, task, "A and B", replies=replies))
    return path, task, {"pair": {"draft": "A and B", "boundary": recorded}}


def test_original_reproduces_and_only_linked_matching_harm_opens_gate(tmp_path):
    path, task, observations = inputs(tmp_path)
    facts = study.evidence([task], observations, "candidate")
    assert "prompt" not in facts["rule_cases"][0]["trace"]["side_calls"][0]
    request = {"case_id": "pair", "disable": ["first_name"], "predicted_output": "A and B", "claim": "Drops requested co-star", "falsified_if": "Pair not restored"}
    issue = {"path": study.MODULE, "kind": "loss", "claim": "Drops requested co-star", "repair": "Preserve pair", "verification": "Disable first_name", "evidence_task_ids": ["pair"], "observations": [{"task_id": "pair", "snapshot_id": "candidate", "output": "A"}], "intervention_indices": [0]}
    diagnosis = RecursiveCARSI._diagnosis(json.dumps({"issues": [issue], "interventions": [request]}), facts)
    report = asyncio.run(study.audit(path, [task], observations, [request]))
    assert report["variants"][-1]["cases"][0]["output"] == "A"
    assert report["hypotheses"][0]["error_attribution_supported"]
    accepted, _ = _diagnostic.repair_gate(diagnosis, facts, {"groups": [{"module_path": study.MODULE, "status": "executed", "report": report}]})
    assert accepted == [issue]
    request["predicted_output"] = "wrong"
    assert not asyncio.run(study.audit(path, [task], observations, [request]))["hypotheses"][0]["error_attribution_supported"]


def test_unseen_side_request_is_unavailable_not_a_new_model_call(tmp_path):
    path, task, observations = inputs(tmp_path)
    repaired = tmp_path / "repaired.py"
    repaired.write_text(SOURCE.replace('"extract"', '"different prompt"'))
    report = asyncio.run(study.audit(repaired, [task], observations))
    assert not report["variants"][-1]["valid"]
    assert "frozen side-model" in report["variants"][-1]["cases"][0]["problem"]


def test_exact_edit_repair_preserves_other_behavior_and_rejects_ambiguous_edit(tmp_path):
    path, task, observations = inputs(tmp_path)
    repaired = tmp_path / "repaired.py"
    fixed = study.apply_edits(SOURCE, {"reason": "Preserve requested pair", "edits": [{"old": 'return text.split(" and ")[0]', "new": "return text"}]})
    repaired.write_text(fixed)
    b = asyncio.run(study.audit(path, [task], observations))
    d = asyncio.run(study.audit(repaired, [task], observations))
    assert study.comparison(b, d) == {"valid": True, "n": 1, "before_score": 0, "after_score": 1, "regressions": []}
    assert 'removeprefix("Answer: ")' in fixed
    with pytest.raises(ValueError, match="exactly once"):
        study.apply_edits(SOURCE, {"reason": "bad", "edits": [{"old": "missing", "new": "x"}]})
