"""Verify actual policy activation, snapshot ancestry, and fixed gates."""
import json
import sys
from pathlib import Path

import pytest
from flashrsi.core.snapshot import Snapshot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_meta_self_repair import META_PATH, acceptable, commit_model_edit, compare, execute_policy, source_of, validate_code  # noqa: E402
from continue_meta_self_repair import corrected_validator  # noqa: E402
sys.path.pop(0)


def test_committed_self_edit_changes_the_next_executed_meta_policy(tmp_path):
    seed = tmp_path / "seed"
    (seed / "runtime").mkdir(parents=True)
    source = (ROOT / "experiments/meta_self_repair_seed" / META_PATH).read_text()
    (seed / META_PATH).write_text(source)
    parent = Snapshot.from_directory(seed, agent_type="compact_repair_meta", component_rules={"code": ("runtime/**",)})
    (tmp_path / "snapshots").mkdir()
    child = commit_model_edit(tmp_path, parent, META_PATH, source,
        {"reason": "Prioritize actual failed observations", "edits": [{"old": "    return evidence", "new": "    return [row for row in evidence if not row['observed']['exact_match']]"}]}, "M1", "meta")
    data = [{"case_id": "good", "observed": {"exact_match": 1}}, {"case_id": "bad", "observed": {"exact_match": 0}}]
    old = execute_policy(source_of(parent, META_PATH), "task", "source", data, [])
    new = execute_policy(source_of(child, META_PATH), "task", "source", data, [])
    assert len(json.loads(old[1]["content"])["evidence"]) == 2
    assert [r["case_id"] for r in json.loads(new[1]["content"])["evidence"]] == ["bad"]
    assert child.parent_id == parent.id
    assert source_of(parent, META_PATH) == source


def test_net_gain_does_not_hide_a_regression():
    before = [{"id": "a", "valid": True, "exact_match": 1}, {"id": "b", "valid": True, "exact_match": 0}, {"id": "c", "valid": True, "exact_match": 0}]
    after = [{"id": "a", "valid": True, "exact_match": 0}, {"id": "b", "valid": True, "exact_match": 1}, {"id": "c", "valid": True, "exact_match": 1}]
    assert not acceptable(compare(before, after))


def test_self_policy_cannot_replace_the_controller_or_read_files():
    source = (ROOT / "experiments/meta_self_repair_seed" / META_PATH).read_text()
    with pytest.raises(ValueError):
        validate_code(source.replace("return evidence", "return open('/tmp/hidden').read()"), "meta")


def test_inherited_getattr_is_not_reported_as_a_new_io_operation():
    original = 'def unchanged(ctx):\n    return getattr(ctx, "value", None)\n\ndef _question_expects_multiple_people(question):\n    return False\n'
    revised = original.replace('return False', 'return True')
    corrected_validator(revised, "task", original)
    with pytest.raises(ValueError, match="introduced"):
        corrected_validator(revised.replace('return True', 'return getattr(question, "secret")'), "task", original)
