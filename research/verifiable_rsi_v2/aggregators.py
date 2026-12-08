from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .schemas import PairedTaskDelta, RolloutRecord
from .scoring import score_prediction


def build_paired_deltas(
    parent_records: list[RolloutRecord],
    cand_records: list[RolloutRecord],
    entropy_field: str = "answer_span_entropy",
) -> list[PairedTaskDelta]:
    parent_map = {r.task_id: r for r in parent_records}
    deltas: list[PairedTaskDelta] = []
    for c in cand_records:
        if c.task_id not in parent_map:
            raise ValueError(f"Missing parent rollout for task_id={c.task_id}")
        p = parent_map[c.task_id]
        pe = float(getattr(p, entropy_field))
        ce = float(getattr(c, entropy_field))
        _, _, p_norm = score_prediction(p.domain, p.extracted_answer or p.raw_output, p.gold_answer)
        _, _, c_norm = score_prediction(c.domain, c.extracted_answer or c.raw_output, c.gold_answer)
        deltas.append(
            PairedTaskDelta(
                task_id=c.task_id,
                domain=c.domain,
                subtask=c.subtask,
                parent_em=p.em,
                cand_em=c.em,
                parent_f1=p.f1,
                cand_f1=c.f1,
                parent_entropy=pe,
                cand_entropy=ce,
                delta_entropy=ce - pe,
                pred_changed=(p_norm != c_norm),
                parent_answer=p.extracted_answer or p.raw_output,
                cand_answer=c.extracted_answer or c.raw_output,
                gold_answer=c.gold_answer,
            )
        )
    return deltas


def _mean(xs: Iterable[float]) -> float:
    vals = list(xs)
    return sum(vals) / len(vals) if vals else 0.0


def _std(xs: Iterable[float]) -> float:
    vals = list(xs)
    if len(vals) <= 1:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _cvar_upper(xs: Iterable[float], alpha: float = 0.25) -> float:
    """Mean of the largest ceil(alpha * n) values (upper tail risk)."""
    vals = sorted(xs, reverse=True)
    if not vals:
        return 0.0
    k = max(1, math.ceil(len(vals) * alpha))
    return sum(vals[:k]) / k


@dataclass
class AggregationReport:
    policy_id: str
    mean_em: float
    mean_f1: float
    worst_domain_em: float
    domain_ems: dict[str, float]
    regressions: int
    improvements: int
    mean_entropy: float
    mean_delta_entropy: float
    std_delta_entropy: float
    cvar_entropy: float
    cvar_delta_entropy: float
    worst_domain_delta_entropy: float
    confident_wrongness_count: int
    silent_entropy_spike_count: int
    # Higher score is better for unified candidate ranking
    b1_mean_score: float
    b2_neg_mean_entropy: float
    b3_neg_cvar_delta_h: float
    b3_neg_mean_std_h: float
    b3_neg_worst_domain_delta_h: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def aggregate_candidate(
    policy_id: str,
    deltas: list[PairedTaskDelta],
    cvar_alpha: float = 0.25,
    std_lambda: float = 1.0,
    spike_threshold: float = 0.05,
) -> AggregationReport:
    if not deltas:
        raise ValueError("Cannot aggregate empty delta list")

    by_domain_em: dict[str, list[float]] = defaultdict(list)
    by_domain_dh: dict[str, list[float]] = defaultdict(list)
    for d in deltas:
        by_domain_em[d.domain].append(d.cand_em)
        by_domain_dh[d.domain].append(d.delta_entropy)

    domain_ems = {k: _mean(v) for k, v in sorted(by_domain_em.items())}
    worst_domain_em = min(domain_ems.values())
    worst_domain_dh = max(_mean(v) for v in by_domain_dh.values())

    mean_em = _mean(d.cand_em for d in deltas)
    mean_f1 = _mean(d.cand_f1 for d in deltas)
    regressions = sum(1 for d in deltas if d.outcome_bucket == "regressed")
    improvements = sum(1 for d in deltas if d.outcome_bucket == "improved")

    entropies = [d.cand_entropy for d in deltas]
    dhs = [d.delta_entropy for d in deltas]
    mean_h = _mean(entropies)
    mean_dh = _mean(dhs)
    std_dh = _std(dhs)
    cvar_h = _cvar_upper(entropies, alpha=cvar_alpha)
    cvar_dh = _cvar_upper(dhs, alpha=cvar_alpha)

    confident_wrong = sum(1 for d in deltas if d.is_confident_wrongness)
    silent_spikes = sum(
        1 for d in deltas if (d.cand_em >= 0.5 and d.delta_entropy > spike_threshold)
    )

    return AggregationReport(
        policy_id=policy_id,
        mean_em=mean_em,
        mean_f1=mean_f1,
        worst_domain_em=worst_domain_em,
        domain_ems=domain_ems,
        regressions=regressions,
        improvements=improvements,
        mean_entropy=mean_h,
        mean_delta_entropy=mean_dh,
        std_delta_entropy=std_dh,
        cvar_entropy=cvar_h,
        cvar_delta_entropy=cvar_dh,
        worst_domain_delta_entropy=worst_domain_dh,
        confident_wrongness_count=confident_wrong,
        silent_entropy_spike_count=silent_spikes,
        b1_mean_score=mean_em,
        b2_neg_mean_entropy=-mean_h,
        b3_neg_cvar_delta_h=-cvar_dh,
        b3_neg_mean_std_h=-(mean_dh + std_lambda * std_dh),
        b3_neg_worst_domain_delta_h=-worst_domain_dh,
    )


@dataclass
class GatedSlice:
    task_id: str
    reason: str      # "entropy_spike" | "confident_disagreement" | "disagreement_and_spike"
    risk_score: float
    delta: PairedTaskDelta


def dual_signal_gate(
    deltas: list[PairedTaskDelta],
    budget_k: int,
    spike_threshold: float = 0.05,
    disagreement_weight: float = 1.0,
) -> list[GatedSlice]:
    """Select up to budget_k highest-risk tasks for offline counterfactual verification.

    Label-FREE selection using ONLY parent/candidate predictions and last-layer entropies:
      Signal 1: Tail entropy spike (delta_entropy > spike_threshold)
      Signal 2: Confident disagreement (pred_changed and delta_entropy <= 0)
    """
    scored: list[GatedSlice] = []
    for d in deltas:
        is_spike = d.delta_entropy > spike_threshold
        is_conf_dis = d.pred_changed and (d.delta_entropy <= 0.0)
        if not (is_spike or is_conf_dis or d.pred_changed):
            continue
        if is_spike and d.pred_changed:
            reason = "disagreement_and_spike"
            risk = disagreement_weight + max(0.0, d.delta_entropy) * 2.0
        elif is_conf_dis:
            # High priority: potential shortcut / confident wrongness
            reason = "confident_disagreement"
            risk = disagreement_weight + abs(d.delta_entropy) + 0.5
        elif is_spike:
            reason = "entropy_spike"
            risk = d.delta_entropy
        else:
            reason = "disagreement"
            risk = disagreement_weight * 0.5 + max(0.0, d.delta_entropy)
        scored.append(GatedSlice(task_id=d.task_id, reason=reason, risk_score=risk, delta=d))

    scored.sort(key=lambda x: (-x.risk_score, x.task_id))
    return scored[:budget_k]


def evaluate_gate_vs_random(
    deltas: list[PairedTaskDelta],
    budget_k: int,
    spike_threshold: float = 0.05,
    random_trials: int = 200,
    seed: int = 20261202,
) -> dict:
    """Compare label-free DualSignalGate against matched-budget Random sampling on catching regressions."""
    total_regressions = sum(1 for d in deltas if d.outcome_bucket == "regressed")
    gated = dual_signal_gate(deltas, budget_k=budget_k, spike_threshold=spike_threshold)
    gated_caught = sum(1 for g in gated if g.delta.outcome_bucket == "regressed")
    gated_recall = (gated_caught / total_regressions) if total_regressions > 0 else None

    rng = random.Random(seed)
    actual_k = min(budget_k, len(deltas))
    rand_caught_list = []
    for _ in range(random_trials):
        sample = rng.sample(deltas, actual_k)
        rand_caught_list.append(sum(1 for d in sample if d.outcome_bucket == "regressed"))
    rand_mean_caught = _mean(rand_caught_list)
    rand_recall = (rand_mean_caught / total_regressions) if total_regressions > 0 else None

    return {
        "budget_k": actual_k,
        "total_tasks": len(deltas),
        "total_regressions": total_regressions,
        "dual_gate_selected": len(gated),
        "dual_gate_caught_regressions": gated_caught,
        "dual_gate_recall": gated_recall,
        "dual_gate_reasons": [
            {
                "task_id": g.task_id,
                "reason": g.reason,
                "risk_score": round(g.risk_score, 4),
                "outcome": g.delta.outcome_bucket,
                "delta_entropy": round(g.delta.delta_entropy, 4),
            }
            for g in gated
        ],
        "random_mean_caught_regressions": rand_mean_caught,
        "random_mean_recall": rand_recall,
    }


def parent_weighted_dual_gate(deltas, budget_k, spike_threshold=0.05,
                              mode="dual", epsilon=0.05):
    """Label-free ranking; labels are consulted only by evaluation, never selection."""
    if budget_k < 0 or epsilon <= 0 or mode not in {
        "dual", "spike_only", "confident_disagreement_only"
    }:
        raise ValueError("Invalid gate settings")
    scored = []
    for d in deltas:
        h, dh, changed = d.parent_entropy, d.delta_entropy, d.pred_changed
        if not all(math.isfinite(v) for v in (h, dh)):
            raise ValueError("Nonfinite entropy")
        w = 1.0 / (max(0.0, h) + epsilon)
        if mode == "spike_only":
            if dh <= spike_threshold:
                continue
            risk, reason = w * dh, "entropy_spike"
        elif mode == "confident_disagreement_only":
            if not changed or dh > 0:
                continue
            risk, reason = w * (1.0 + abs(dh)), "confident_disagreement"
        elif changed and dh > spike_threshold:
            risk, reason = w * (1.5 + 2.0 * dh), "disagreement_and_spike"
        elif changed and dh <= 0:
            risk, reason = w * (1.2 + abs(dh)), "confident_disagreement"
        elif changed:
            risk, reason = w * (1.0 + dh), "disagreement"
        elif dh > spike_threshold:
            risk, reason = w * dh, "entropy_spike"
        else:
            continue
        scored.append(GatedSlice(d.task_id, reason, risk, d))
    return sorted(scored, key=lambda x: (-x.risk_score, x.task_id))[:budget_k]


def evaluate_gate_ablation(deltas, budget_k, spike_threshold=0.05,
                           random_trials=200, seed=20261202):
    if budget_k < 0 or random_trials < 1:
        raise ValueError("Invalid budget/trials")
    total = sum(d.outcome_bucket == "regressed" for d in deltas)

    def metrics(selected):
        caught = sum(d.outcome_bucket == "regressed" for d in selected)
        return {"selected": len(selected), "caught_regressions": caught,
                "recall": caught / total if total else None,
                "precision_on_errors": sum(d.cand_em < 0.5 for d in selected) / len(selected)
                    if selected else None,
                "regression_precision": caught / len(selected) if selected else None,
                "selected_ids": [d.task_id for d in selected]}

    result = {"budget_k": budget_k, "total_regressions": total, "total_tasks": len(deltas)}
    for name, mode in [("parent_weighted_dual", "dual"), ("spike_only", "spike_only"),
                       ("confident_disagreement_only", "confident_disagreement_only")]:
        result[name] = metrics([g.delta for g in parent_weighted_dual_gate(
            deltas, budget_k, spike_threshold, mode)])
    result["v1_unweighted_dual"] = metrics([g.delta for g in dual_signal_gate(
        deltas, budget_k, spike_threshold)])
    rng = random.Random(seed)
    trials = [metrics(rng.sample(deltas, min(budget_k, len(deltas)))) for _ in range(random_trials)]
    result["random"] = {key: _mean(t[key] for t in trials) if trials[0][key] is not None else None
                        for key in ("selected", "caught_regressions", "recall", "precision_on_errors",
                                    "regression_precision")}
    result["random"].update(trials=random_trials, seed=seed)
    result["precision_on_errors_definition"] = "selected candidate EM < 0.5 / selected count"
    return result
