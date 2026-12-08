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


def sandbox_counterfactual_report(raw_records, tasks, code, selected_ids, deltas):
    """Replay the candidate's exact raw drafts; causal claims apply only to post rules.

    Prompt changes cannot be counterfactually switched offline and are reported as
    paired regressions rather than attributed to a rule.
    """
    from .policy_sandbox import apply_post_rules
    from .scoring import score_prediction
    records = {r.task_id: r for r in raw_records}
    lookup = {t.task_id: t for t in tasks}
    rows = [{"answer": records[tid].raw_output, "question": lookup[tid].question,
             "context": lookup[tid].context} for tid in selected_ids]
    full = apply_post_rules(code, rows)
    disabled = {rule: apply_post_rules(code, rows, [rule])["outputs"] for rule in full["rule_ids"]}
    evidence = []
    for idx, tid in enumerate(selected_ids):
        rec = records[tid]
        base_em = score_prediction(rec.domain, rec.raw_output, rec.gold_answer)[0]
        full_em = score_prediction(rec.domain, full["outputs"][idx], rec.gold_answer)[0]
        loo = {}
        for rule, outputs in disabled.items():
            em = score_prediction(rec.domain, outputs[idx], rec.gold_answer)[0]
            loo[rule] = {"disabled_output": outputs[idx], "disabled_em": em,
                         "restores_correctness": full_em < base_em and em > full_em}
        delta = next(d for d in deltas if d.task_id == tid)
        evidence.append({"task_id": tid, "raw_draft": rec.raw_output, "raw_em": base_em,
                         "full_output": full["outputs"][idx], "full_em": full_em,
                         "parent_answer": delta.parent_answer, "parent_em": delta.parent_em,
                         "parent_entropy": delta.parent_entropy, "candidate_entropy": delta.cand_entropy,
                         "delta_entropy": delta.delta_entropy, "pred_changed": delta.pred_changed,
                         "rule_leave_one_out": loo,
                         "implicated_rules": [r for r, v in loo.items() if v["restores_correctness"]]})
    domains = sorted({d.domain for d in deltas})
    domain_changes = {domain: sum(d.cand_em - d.parent_em for d in deltas if d.domain == domain)
                      / sum(d.domain == domain for d in deltas) for domain in domains}
    blocked = any(v < 0 for v in domain_changes.values()) or any(e["implicated_rules"] for e in evidence)
    return {"blocked": blocked, "domain_em_changes": domain_changes, "evidence": evidence,
            "all_regression_ids": [d.task_id for d in deltas if d.outcome_bucket == "regressed"],
            "causal_scope": "Post-rule interventions on identical candidate raw drafts; prompt effects unassigned",
            "gpu_calls": 0, "api_calls": 0}
