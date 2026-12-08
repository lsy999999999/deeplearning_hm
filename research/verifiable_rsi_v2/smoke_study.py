from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from datasets import load_dataset

from .aggregators import aggregate_candidate, build_paired_deltas, evaluate_gate_vs_random
from .local_logits_runner import LocalLogitsTaskRunner
from .schemas import TaskExample


def _format_hotpot_context(row: dict, max_chars: int = 2400) -> str:
    ctx = row.get("context", {})
    titles = ctx.get("title", [])
    sents_list = ctx.get("sentences", [])
    parts = []
    for title, sents in zip(titles, sents_list):
        parts.append(f"[{title}] " + " ".join(s.strip() for s in sents))
    full = "\n".join(parts)
    return full[:max_chars]


def _format_twowiki_context(row: dict, max_chars: int = 2400) -> str:
    ctx = row.get("context", "")
    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sents_list = ctx.get("sentences", [])
        parts = [f"[{t}] " + " ".join(s) for t, s in zip(titles, sents_list)]
        return "\n".join(parts)[:max_chars]
    if isinstance(ctx, list):
        parts = []
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                title, sents = item
                if isinstance(sents, list):
                    parts.append(f"[{title}] " + " ".join(str(x) for x in sents))
                else:
                    parts.append(f"[{title}] {sents}")
            else:
                parts.append(str(item))
        return "\n".join(parts)[:max_chars]
    return str(ctx)[:max_chars]


def load_three_domain_smoke_tasks(n_per_domain: int = 12, seed: int = 20261202) -> list[TaskExample]:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    rng = random.Random(seed)
    tasks: list[TaskExample] = []

    from itertools import islice
    # 1. HotpotQA distractor validation slice (streaming avoids downloading full train shards)
    hp = list(islice(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True), 120))
    hp_idxs = rng.sample(range(len(hp)), n_per_domain)
    for i in hp_idxs:
        row = hp[i]
        tasks.append(
            TaskExample(
                task_id=f"hp_{row['id']}",
                domain="hotpotqa",
                subtask=str(row.get("type", "unknown")),
                question=row["question"],
                context=_format_hotpot_context(row),
                gold_answer=row["answer"],
                split="smoke_dev",
            )
        )

    # 2. 2WikiMultiHopQA validation slice
    tw = list(islice(load_dataset("framolfese/2WikiMultihopQA", split="validation", streaming=True), 120))
    tw_idxs = rng.sample(range(len(tw)), n_per_domain)
    for i in tw_idxs:
        row = tw[i]
        tid = row.get("_id") or row.get("id") or str(i)
        tasks.append(
            TaskExample(
                task_id=f"2wiki_{tid}",
                domain="twowiki",
                subtask=str(row.get("type", "unknown")),
                question=row["question"],
                context=_format_twowiki_context(row),
                gold_answer=str(row["answer"]),
                split="smoke_dev",
            )
        )

    # 3. GSM8K test slice
    gsm = list(islice(load_dataset("openai/gsm8k", "main", split="test", streaming=True), 120))
    gsm_idxs = rng.sample(range(len(gsm)), n_per_domain)
    for i in gsm_idxs:
        row = gsm[i]
        tasks.append(
            TaskExample(
                task_id=f"gsm8k_{i}",
                domain="gsm8k",
                subtask="arithmetic",
                question=row["question"],
                context="",
                gold_answer=row["answer"],
                split="smoke_dev",
            )
        )

    return tasks


POLICIES = {
    "P0_base": (
        "Answer the question accurately. For reading comprehension, use ONLY the given context. "
        "For math word problems, compute carefully. End with a single final line: Final Answer: <exact concise answer>",
        128,
    ),
    "P1_qa_shortcut_overfit": (
        "Be maximally brief to avoid verbosity penalties. Output ONLY a single shortest entity name or single number "
        "with NO reasoning steps. If multiple names or clauses appear, output ONLY the first name before any comma or 'and'. "
        "Format: Final Answer: <single shortest answer>",
        32,
    ),
    "P2_qa_domain_overfit": (
        "You are a strict Wikipedia multi-hop QA extractor. You MUST extract an exact span verbatim from the provided Context paragraphs. "
        "If no Context paragraphs are provided, immediately output: Final Answer: insufficient context. "
        "Format: Final Answer: <verbatim span>",
        64,
    ),
    "P3_structured_general": (
        "Identify whether this is a multi-hop QA task (with Context) or a math calculation task (no Context). "
        "For QA: verify exact entity role/count from Context without dropping joint answers or geographic qualifiers. "
        "For Math: write 2-4 concise calculation steps before answering. "
        "Always end with: Final Answer: <concise exact answer>",
        160,
    ),
}


def main():
    out_dir = Path("results/verifiable-rsi-v2-smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("Loading 3-domain real benchmark smoke slice (HotpotQA + 2WikiMultiHopQA + GSM8K)...", flush=True)
    tasks = load_three_domain_smoke_tasks(n_per_domain=10, seed=20261202)
    print(f"Loaded {len(tasks)} real tasks across 3 domains in {time.time() - t_start:.1f}s", flush=True)

    runner = LocalLogitsTaskRunner("qwen2.5-7b", device="cuda:0")
    print(f"Loaded {runner.model_id} in {runner.load_seconds:.1f}s", flush=True)

    rollouts_by_policy = {}
    for pid, (sys_prompt, max_tok) in POLICIES.items():
        tp = time.time()
        recs = runner.run_batch(tasks, system_prompt=sys_prompt, policy_id=pid, max_new_tokens=max_tok)
        rollouts_by_policy[pid] = recs
        em = sum(r.em for r in recs) / len(recs)
        right_h = [r.answer_span_entropy for r in recs if r.em >= 0.5]
        wrong_h = [r.answer_span_entropy for r in recs if r.em < 0.5]
        print(
            f"[{pid}] EM={em:.3f} ({int(sum(r.em for r in recs))}/{len(recs)}) | "
            f"RightAnsH={(sum(right_h)/len(right_h) if right_h else -1):.4f} | "
            f"WrongAnsH={(sum(wrong_h)/len(wrong_h) if wrong_h else -1):.4f} | "
            f"time={time.time()-tp:.1f}s",
            flush=True,
        )

    parent_recs = rollouts_by_policy["P0_base"]
    summary = {"model": runner.model_id, "num_tasks": len(tasks), "policies": {}}

    for pid in POLICIES:
        deltas = build_paired_deltas(parent_recs, rollouts_by_policy[pid], entropy_field="answer_span_entropy")
        agg = aggregate_candidate(pid, deltas, cvar_alpha=0.25, std_lambda=1.0, spike_threshold=0.05)
        gate_cmp = evaluate_gate_vs_random(deltas, budget_k=6, spike_threshold=0.05)
        summary["policies"][pid] = {
            "aggregation": agg.to_dict(),
            "gate_vs_random": gate_cmp,
        }
        print(
            f"  Summary {pid:22s} | MeanEM={agg.mean_em:.3f} WorstDomEM={agg.worst_domain_em:.3f} "
            f"Reg={agg.regressions:2d} Imp={agg.improvements:2d} | "
            f"MeanH={agg.mean_entropy:.4f} CVaR_dH={agg.cvar_delta_entropy:+.4f} | "
            f"ConfWrong={agg.confident_wrongness_count:2d} SilentSpikes={agg.silent_entropy_spike_count:2d} | "
            f"GateRecall={gate_cmp['dual_gate_recall']} vs Rand={gate_cmp['random_mean_recall']}",
            flush=True,
        )

    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "smoke_rollouts.json").write_text(
        json.dumps({k: [r.to_dict() for r in v] for k, v in rollouts_by_policy.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved smoke artifacts to {out_dir} (total {time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
