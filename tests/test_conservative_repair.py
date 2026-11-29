"""Behavioral checks for the positional-rule retraction and its limits."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from repair_upstream_truncation import PARENT, retract, summary  # noqa: E402
from run_upstream_diagnosis import load_module  # noqa: E402
sys.path.pop(0)


def repaired_module(tmp_path):
    original = (PARENT / "source/original.py").read_text()
    path = tmp_path / "repaired.py"
    path.write_text(retract(original))
    return load_module(path)


@pytest.mark.parametrize("question", [
    "Who make up the leading cast of Silver Harbor?",
    "Who comprise the cast of Silver Harbor?",
    "Who stars in Silver Harbor?",
])
@pytest.mark.parametrize("answer", ["Mira Stone and Owen Reed", "Owen Reed and Mira Stone"])
def test_requested_people_are_preserved_independent_of_wording_and_name_order(tmp_path, question, answer):
    module = repaired_module(tmp_path)
    context = "Silver Harbor stars Mira Stone and Owen Reed."
    assert (module._deterministic_rescues(context, question, answer) or answer) == answer


def test_retraction_does_not_pretend_to_infer_the_director_and_gate_keeps_failure(tmp_path):
    module = repaired_module(tmp_path)
    context = "Silver Harbor was directed by Mira Stone. Owen Reed starred in Silver Harbor."
    question, answer = "Who directed Silver Harbor?", "Mira Stone and Owen Reed"
    assert (module._deterministic_rescues(context, question, answer) or answer) == answer
    assert (module._deterministic_rescues(context, question, "Mira Stone") or "Mira Stone") == "Mira Stone"
    row = {"task_id": "constructed-only", "B": {"metrics": {"exact_match": 1}}, "E": {"metrics": {"exact_match": 0}}}
    assert summary([row], "B", "E")["regressions"] == ["constructed-only"]


def test_patch_rejects_a_different_source_instead_of_editing_the_wrong_block():
    with pytest.raises(ValueError, match="exactly one"):
        retract("def different_version():\n    return None\n")
