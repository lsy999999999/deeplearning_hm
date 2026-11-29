"""Check deletion safeguards without model calls or assuming semantic truth."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_evidence_selection import PARENT, TEMPLATE, build_source  # noqa: E402
from run_upstream_diagnosis import Trace, load_module  # noqa: E402
sys.path.pop(0)


@pytest.fixture
def module(tmp_path):
    source = build_source((PARENT / "candidate/middleware/answer_normalizer.py").read_text(), TEMPLATE.read_text())
    path = tmp_path / "candidate.py"
    path.write_text(source)
    return load_module(path)


CONTEXT = "Mira Stone directed Silver Harbor. Owen Reed starred in Silver Harbor."
PROPOSAL = {"status": "select", "requested_relation": "directed Silver Harbor", "decisions": [
    {"name": "Mira Stone", "action": "keep", "quote": "Mira Stone directed Silver Harbor.", "reason": "director"},
    {"name": "Owen Reed", "action": "exclude", "quote": "Owen Reed starred in Silver Harbor.", "reason": "actor, not evidence of requested director role"},
]}


class Replies:
    def __init__(self, values):
        self.values = list(values)
        self.trace = Trace()
        self.purposes = []

    async def side_text(self, prompt, *, purpose, max_tokens):
        assert '"expected"' not in prompt and '"ground_truth"' not in prompt
        self.purposes.append(purpose)
        return json.dumps(self.values.pop(0))


@pytest.mark.parametrize("answer", ["Mira Stone and Owen Reed", "Owen Reed and Mira Stone"])
def test_evidence_and_review_can_select_a_name_in_either_position(module, answer):
    ctx = Replies([PROPOSAL, {"verdict": "supported", "selected_names": ["Mira Stone"], "reason": "role supported"}])
    result = asyncio.run(module._select_evidence_supported_people(answer, CONTEXT, "Who directed Silver Harbor?", ctx))
    assert result == "Mira Stone"
    assert ctx.purposes == ["person_subset_proposal", "person_subset_verification"]


def test_real_quote_does_not_override_semantic_criticism(module):
    ctx = Replies([PROPOSAL, {"verdict": "unsupported", "selected_names": ["Mira Stone"], "reason": "question asks for the actors instead"}])
    assert asyncio.run(module._select_evidence_supported_people("Mira Stone and Owen Reed", CONTEXT, "Who starred?", ctx)) is None


@pytest.mark.parametrize("mutation", ["fake_quote", "duplicate_name", "new_name"])
def test_invalid_citation_or_coverage_never_reaches_the_verifier(module, mutation):
    value = json.loads(json.dumps(PROPOSAL))
    if mutation == "fake_quote":
        value["decisions"][1]["quote"] = "Owen Reed was not the director."
    elif mutation == "duplicate_name":
        value["decisions"][1]["name"] = "Mira Stone"
    else:
        value["decisions"][1]["name"] = "Unlisted Person"
    ctx = Replies([value])
    assert asyncio.run(module._select_evidence_supported_people("Mira Stone and Owen Reed", CONTEXT, "Who directed?", ctx)) is None
    assert len(ctx.purposes) == 1


def test_unknown_preserves_and_a_single_name_makes_no_extra_call(module):
    ctx = Replies([{"status": "unknown", "reason": "no role evidence"}])
    assert asyncio.run(module._select_evidence_supported_people("Mira Stone and Owen Reed", "Both attended.", "Who directed?", ctx)) is None
    ctx = Replies([])
    assert asyncio.run(module._select_evidence_supported_people("Mira Stone", CONTEXT, "Who directed?", ctx)) is None
    assert not ctx.purposes
