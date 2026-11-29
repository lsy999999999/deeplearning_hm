"""Controller integration checks, not empirical model samples."""
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("controlled_diagnosis", Path(__file__).resolve().parents[1] / "scripts/run_controlled_diagnosis.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def prediction(unit):
    evidence = study.visible(unit)
    case = next(c for c in evidence["rule_cases"] if c["task_id"].endswith("learn-0"))
    request = {"case_id": case["id"], "disable": ["shorten"], "predicted_output": case["answer"].lower() if unit["kind"] == "conflict" else case["answer"], "claim": "Truncation destroys full name", "falsified_if": "Full name is not restored"}
    return {"issues": [{"path": study.MODULE, "kind": "truncation", "claim": request["claim"], "repair": "Preserve names", "verification": "Disable shorten", "evidence_task_ids": [case["task_id"]], "observations": [{"task_id": case["task_id"], "snapshot_id": evidence["candidate_snapshot_id"], "output": case["observed_output"]}], "intervention_indices": [0]}], "interventions": [request]}


def test_freeze_hides_references_and_rejects_mutation_and_overwrite(tmp_path):
    root = tmp_path / "experiment"
    study.prepare(root)
    study.check_freeze(root)
    payload = json.loads((root / "diagnosis.request.json").read_text())
    visible = json.loads(payload["messages"][1]["content"])
    assert len(visible) == 12
    assert all("kind" not in u for u in visible)
    assert "expected" not in payload["messages"][1]["content"]
    assert "sealed-" not in payload["messages"][1]["content"]
    with pytest.raises(FileExistsError):
        study.prepare(root)
    (root / "fixtures.sealed.json").write_text("[]")
    with pytest.raises(ValueError, match="Frozen inputs changed"):
        study.check_freeze(root)


@pytest.mark.parametrize("kind", ["harmful", "conflict", "inactive", "useful"])
def test_real_frozen_native_audit_has_expected_positive_and_negative_controls(tmp_path, kind):
    unit = next(u for u in study.fixtures() if u["kind"] == kind)
    proposed = prediction(unit) if kind in {"harmful", "conflict"} else {"issues": [], "interventions": []}
    record = asyncio.run(study.diagnose(unit, proposed, tmp_path))
    assert record["schema_valid"]
    assert bool(record["supported"]) == (kind in {"harmful", "conflict"})
    controls = asyncio.run(study.controls(unit, record, tmp_path))
    for split in ("learning", "heldout"):
        if kind in {"harmful", "conflict"}:
            assert controls[split]["B"]["score"] == .5
            assert controls[split]["C"]["cases"][0]["correct"]
        else:
            assert controls[split]["B"]["score"] == 1
            assert controls[split]["C"] is None
    if kind == "conflict":
        interaction = record["audit"]["groups"][0]["report"]["interactions"][0]
        assert interaction["difference_in_differences"] == 0
        assert [r["difference_in_differences"] for r in interaction["case_effects"]] == [-1, 1]


def test_general_repair_preserves_useful_case_and_passes_sealed_names(tmp_path):
    unit = next(u for u in study.fixtures() if u["kind"] == "harmful")
    repaired = unit["source"].replace('return answer.partition(",")[0]', 'return answer if "geographic" in evidence["question"] else answer.partition(",")[0]')
    result = asyncio.run(study.evaluate_repair(unit, {"source": repaired, "reason": "Respect requested geographic qualifier"}, tmp_path))
    assert result["accepted"]
    assert result["heldout_comparison"]["after_score"] == 1
    unchanged = asyncio.run(study.evaluate_repair(unit, {"source": unit["source"], "reason": "No edit"}, tmp_path))
    assert unchanged["status"] == "no_code_change"


def test_wrong_prediction_or_stale_output_cannot_open_gate(tmp_path):
    unit = next(u for u in study.fixtures() if u["kind"] == "harmful")
    proposed = prediction(unit)
    proposed["interventions"][0]["predicted_output"] = "wrong"
    result = asyncio.run(study.diagnose(unit, proposed, tmp_path))
    assert result["schema_valid"] and not result["supported"]
    proposed["issues"][0]["observations"][0]["output"] = "stale"
    assert not asyncio.run(study.diagnose(unit, proposed, tmp_path))["schema_valid"]
