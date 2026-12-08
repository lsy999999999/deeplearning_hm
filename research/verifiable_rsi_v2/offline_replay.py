from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .schemas import RolloutRecord
from .scoring import score_prediction


@dataclass
class ReplayRule:
    rule_id: str
    fn: Callable[[str, str, str], str]   # (answer, question, context) -> answer


@dataclass
class CounterfactualOutcome:
    task_id: str
    baseline_output: str
    baseline_em: float
    full_candidate_output: str
    full_candidate_em: float
    rule_leave_one_out: dict[str, dict] = field(default_factory=dict)
    implicated_rules: list[str] = field(default_factory=list)


class OfflineReplaySimulator:
    """Dream-RSI-inspired lightweight offline replay simulator for verifiable self-modification.

    Freezes historical task rollouts (raw drafts + context + question) so candidate
    post-processing rules or constraint patches can be evaluated and counterfactually
    ablated at ZERO online LLM rollout cost.
    """

    def __init__(self, world_rollouts: list[RolloutRecord], task_lookup: dict[str, tuple[str, str]]):
        """
        Args:
            world_rollouts: Frozen parent rollouts forming the offline replay world.
            task_lookup: Mapping task_id -> (question, context).
        """
        self.world = {r.task_id: r for r in world_rollouts}
        self.task_lookup = task_lookup

    @staticmethod
    def apply_rules(
        raw_answer: str,
        question: str,
        context: str,
        rules: list[ReplayRule],
        disabled_ids: set[str] | None = None,
    ) -> str:
        disabled = disabled_ids or set()
        out = raw_answer
        for r in rules:
            if r.rule_id in disabled:
                continue
            out = r.fn(out, question, context)
        return out

    def counterfactually_verify(
        self,
        task_ids: list[str],
        rules: list[ReplayRule],
    ) -> list[CounterfactualOutcome]:
        """Run leave-one-out rule interventions on gated high-risk tasks offline."""
        outcomes: list[CounterfactualOutcome] = []
        for tid in task_ids:
            if tid not in self.world:
                continue
            rec = self.world[tid]
            question, context = self.task_lookup[tid]
            base_ans = rec.extracted_answer or rec.raw_output
            base_em, _, _ = score_prediction(rec.domain, base_ans, rec.gold_answer)

            full_ans = self.apply_rules(base_ans, question, context, rules)
            full_em, _, _ = score_prediction(rec.domain, full_ans, rec.gold_answer)

            loo: dict[str, dict] = {}
            implicated: list[str] = []
            for r in rules:
                ablated_ans = self.apply_rules(base_ans, question, context, rules, disabled_ids={r.rule_id})
                ablated_em, _, _ = score_prediction(rec.domain, ablated_ans, rec.gold_answer)
                restores = (full_em < base_em) and (ablated_em > full_em)
                loo[r.rule_id] = {
                    "disabled_output": ablated_ans,
                    "disabled_em": ablated_em,
                    "restores_correctness": restores,
                }
                if restores:
                    implicated.append(r.rule_id)

            outcomes.append(
                CounterfactualOutcome(
                    task_id=tid,
                    baseline_output=base_ans,
                    baseline_em=base_em,
                    full_candidate_output=full_ans,
                    full_candidate_em=full_em,
                    rule_leave_one_out=loo,
                    implicated_rules=implicated,
                )
            )
        return outcomes
