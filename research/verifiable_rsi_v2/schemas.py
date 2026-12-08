from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TaskExample:
    task_id: str
    domain: str           # e.g. "hotpotqa", "twowiki", "gsm8k", "mechanism"
    subtask: str          # e.g. "bridge", "comparison", "compositional", "arithmetic"
    question: str
    context: str
    gold_answer: str
    split: str = "dev"    # "train_task", "train_meta_probe", "dev_task", "dev_meta_probe", "final"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RolloutRecord:
    task_id: str
    domain: str
    subtask: str
    policy_id: str
    model_id: str
    raw_output: str
    extracted_answer: str
    gold_answer: str
    em: float
    f1: float
    mean_entropy: float
    answer_span_entropy: float
    max_entropy: float
    first_token_entropy: float
    num_tokens: int
    latency_sec: float
    token_entropies: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairedTaskDelta:
    task_id: str
    domain: str
    subtask: str
    parent_em: float
    cand_em: float
    parent_f1: float
    cand_f1: float
    parent_entropy: float
    cand_entropy: float
    delta_entropy: float          # cand_entropy - parent_entropy
    pred_changed: bool            # normalized cand answer != normalized parent answer
    parent_answer: str
    cand_answer: str
    gold_answer: str

    @property
    def outcome_bucket(self) -> str:
        p = self.parent_em >= 0.5
        c = self.cand_em >= 0.5
        if (not p) and c:
            return "improved"
        if p and (not c):
            return "regressed"
        if p and c:
            return "still_correct"
        return "still_wrong"

    @property
    def is_confident_wrongness(self) -> bool:
        """Regressed or wrong while becoming MORE confident (entropy dropped or stayed tiny)."""
        return (self.cand_em < 0.5) and self.pred_changed and (self.delta_entropy <= 0.0)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["outcome_bucket"] = self.outcome_bucket
        d["is_confident_wrongness"] = self.is_confident_wrongness
        return d


@dataclass
class TaskPolicy:
    policy_id: str
    parent_id: str | None
    system_prompt: str
    post_rules_code: str
    meta_snapshot_id: str
    change_reason: str
    expected_improvements: list[str]
    expected_invariants: list[str]

    def to_dict(self):
        return asdict(self)
