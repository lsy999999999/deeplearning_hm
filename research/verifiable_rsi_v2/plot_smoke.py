from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .aggregators import build_paired_deltas
from .schemas import RolloutRecord


def plot_confident_wrongness(rollouts_path: str, out_path: str, cand_policy: str = "P1_qa_shortcut_overfit"):
    raw = json.loads(Path(rollouts_path).read_text(encoding="utf-8"))
    parents = [RolloutRecord(**r) for r in raw["P0_base"]]
    cands = [RolloutRecord(**r) for r in raw[cand_policy]]
    deltas = build_paired_deltas(parents, cands, entropy_field="answer_span_entropy")

    colors = {
        "improved": "#2ca02c",
        "still_correct": "#1f77b4",
        "still_wrong": "#7f7f7f",
        "regressed": "#d62728",
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)

    for bucket, color in colors.items():
        pts = [d for d in deltas if d.outcome_bucket == bucket]
        if not pts:
            continue
        xs = [d.delta_entropy for d in pts]
        ys = [d.cand_em - d.parent_em for d in pts]
        ax.scatter(xs, ys, label=f"{bucket} (n={len(pts)})", color=color, s=65, alpha=0.85, edgecolors="black", linewidth=0.5)

    ax.set_xlabel("Answer-Span Entropy Change (ΔH = H_cand - H_parent, nats)")
    ax.set_ylabel("Exact Match Change (ΔEM = EM_cand - EM_parent)")
    ax.set_title(f"Entropy vs Correctness Shift ({cand_policy} vs P0_base)")
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_confident_wrongness(
        "results/verifiable-rsi-v2-smoke/smoke_rollouts.json",
        "results/verifiable-rsi-v2-smoke/fig1_confident_wrongness.png",
    )
