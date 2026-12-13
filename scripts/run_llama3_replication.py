"""Resumable Meta-Llama-3-8B-Instruct cross-backbone replication on the exact 1,080 frozen tasks.

Runs entirely zero-API on a single 24GB GPU (FP16 inference + FP32 full-vocab exact entropy):
  Stage 0: Download ungated NousResearch/Meta-Llama-3-8B-Instruct + rebuild exact 1,080 tasks
  Stage 1: FP16 batch=1 vs batch=4 equivalence preflight (12 dev tasks)
  Stage 2: Evaluate seed_task + all 15 unique Qwen-evolved candidate policies on dev_task (120 tasks)
  Stage 3: Dev-only P0 r_max Pareto selection, A1 aggregators, A2 gate ablation, A6 gate-off replay
  Stage 4: Unseal 600 final tasks, evaluate all unique selected policies, Paired Bootstrap & reports
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download

from research.verifiable_rsi_v2.aggregators import (
    aggregate_candidate,
    build_paired_deltas,
    evaluate_gate_ablation,
)
from research.verifiable_rsi_v2.data_guard import GROUPS, POOLS, canonical_hash, validate_pool_contract
from research.verifiable_rsi_v2.local_logits_runner import LocalLogitsTaskRunner
from research.verifiable_rsi_v2.policy_sandbox import apply_post_rules
from research.verifiable_rsi_v2.run_qwen_rsi_study import BASE_PROMPT
from research.verifiable_rsi_v2.schemas import RolloutRecord, TaskExample
from research.verifiable_rsi_v2.scoring import score_prediction
from scripts.prepare_followup_data import COUNTS, SOURCES, context_text, question_hash

EXPECTED_POOL_SHA = "14e95d0142752e13d8353c4975e586ad60e799d76b4e4d479a47aa159d204bd0"
DOMAIN_LIMITS = {"hotpotqa": 256, "twowiki": 256, "gsm8k": 512}
MODEL_REPO = "NousResearch/Meta-Llama-3-8B-Instruct"
MODEL_REV = "53346005fb0ef11d3b6a83b12c895cca40156b6c"
MODEL_LOCAL_DIR = Path(os.environ.get("LLAMA3_MODEL_DIR", str(ROOT / "models" / "Meta-Llama-3-8B-Instruct")))
OUT_DIR = ROOT / "results" / "llama3-8b-v2.2-replication"
DATA_DIR = ROOT / "configs" / "study_v2"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def update_status(stage: str, detail: str, done: int = 0, total: int = 0, extra: dict | None = None) -> None:
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "stage": stage,
        "detail": detail,
        "done": done,
        "total": total,
        "pct": round(100.0 * done / total, 1) if total > 0 else 0.0,
        "pid": os.getpid(),
    }
    if extra:
        payload.update(extra)
    write_json(OUT_DIR / "STATUS.json", payload)
    print(f"[{payload['updated_at']}] [{stage}] {detail} ({done}/{total} = {payload['pct']}%)", flush=True)


MODELSCOPE_BASE = "https://www.modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct/resolve/master"
MODEL_REQUIRED_FILES = [
    ("config.json", 100),
    ("generation_config.json", 50),
    ("model.safetensors.index.json", 1000),
    ("special_tokens_map.json", 20),
    ("tokenizer.json", 1_000_000),
    ("tokenizer_config.json", 1000),
    ("model-00001-of-00004.safetensors", 4_900_000_000),
    ("model-00002-of-00004.safetensors", 4_900_000_000),
    ("model-00003-of-00004.safetensors", 4_900_000_000),
    ("model-00004-of-00004.safetensors", 1_100_000_000),
]


def ensure_model() -> str:
    MODEL_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale 0-byte hf-mirror incomplete files so disk isn't wasted
    hf_cache_dir = MODEL_LOCAL_DIR / ".cache"
    if hf_cache_dir.exists():
        import shutil
        shutil.rmtree(hf_cache_dir, ignore_errors=True)

    total = len(MODEL_REQUIRED_FILES)
    for idx, (fname, min_bytes) in enumerate(MODEL_REQUIRED_FILES, 1):
        target = MODEL_LOCAL_DIR / fname
        aria_ctrl = MODEL_LOCAL_DIR / f"{fname}.aria2"
        if target.exists() and not aria_ctrl.exists() and target.stat().st_size >= min_bytes:
            update_status("stage0_model", f"Verified {fname} ({target.stat().st_size/1e9:.2f} GB)", idx, total)
            continue
        url = f"{MODELSCOPE_BASE}/{fname}"
        update_status("stage0_model", f"Downloading {fname} via 16-conn aria2c (ModelScope CDN)", idx - 1, total)
        cmd = [
            "aria2c",
            "-c",
            "-x", "16",
            "-s", "16",
            "-k", "1M",
            "--max-tries=10",
            "--retry-wait=3",
            "--summary-interval=5",
            "--console-log-level=notice",
            "-d", str(MODEL_LOCAL_DIR),
            "-o", fname,
            url,
        ]
        subprocess.run(cmd, check=True)
        assert target.exists() and target.stat().st_size >= min_bytes, f"Download incomplete for {fname}"
        update_status("stage0_model", f"Downloaded {fname} ({target.stat().st_size/1e9:.2f} GB)", idx, total)

    shards = sorted(MODEL_LOCAL_DIR.glob("*.safetensors"))
    assert len(shards) == 4, f"Expected 4 safetensors in {MODEL_LOCAL_DIR}, got {len(shards)}"
    update_status("stage0_model", f"Model ready: 4 safetensors shards verified", total, total)
    return str(MODEL_LOCAL_DIR)


def pick_best_cuda_device(min_free_gib: float = 20.0) -> str:
    n = torch.cuda.device_count()
    assert n > 0, "No CUDA GPUs visible"
    best_idx, best_free = 0, -1
    info_list = []
    for i in range(n):
        free_b, total_b = torch.cuda.mem_get_info(i)
        free_g = free_b / (1024 ** 3)
        total_g = total_b / (1024 ** 3)
        info_list.append(f"gpu{i}:{free_g:.1f}/{total_g:.1f}GiB")
        if free_b > best_free:
            best_free = free_b
            best_idx = i
    best_free_g = best_free / (1024 ** 3)
    print(f"[GPU-SELECT] Visible GPUs: {', '.join(info_list)} -> selected cuda:{best_idx} ({best_free_g:.1f} GiB free)", flush=True)
    if best_free_g < min_free_gib:
        raise RuntimeError(f"No GPU with >= {min_free_gib} GiB free (best cuda:{best_idx} has {best_free_g:.1f} GiB)")
    return f"cuda:{best_idx}"


def ensure_frozen_data() -> tuple[dict[str, list[TaskExample]], dict[str, str], dict]:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    manifest_path = DATA_DIR / "DATA_MANIFEST.json"
    tasks_path = DATA_DIR / "tasks.json"
    sealed_path = DATA_DIR / "final_gold_sealed.json"

    if manifest_path.exists() and tasks_path.exists() and sealed_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    else:
        update_status("stage0_data", "Rebuilding exact 1,080 frozen tasks using 61999e6 exposure ledger")
        sources_meta = json.loads(
            (ROOT / "results/qwen2.5-7b-followup-main-public/dataset_sources.json").read_text(encoding="utf-8")
        )
        ledger = json.loads((ROOT / "exposure_ledger_61999e6.json").read_text(encoding="utf-8"))
        old_ids, old_q = set(ledger["task_ids"]), set(ledger["question_sha256"])

        pools = {p: [] for p in POOLS}
        used_ids, used_q, audits = set(), set(), {}
        step = 0
        for domain, (repo, config, final_split) in SOURCES.items():
            rev = sources_meta[domain]["revision"]
            for split in ("train", final_split):
                step += 1
                update_status("stage0_data", f"Streaming {domain}/{split}@{rev[:10]}", step - 1, 6)
                ds = load_dataset(repo, config, split=split, revision=rev, streaming=True)
                ds = ds.map(lambda row, index: {"source_ordinal": index}, with_indices=True)
                ds = ds.shuffle(seed=20261202, buffer_size=2048)
                destinations = ["final"] if split == final_split else list(POOLS[:-1])
                dest_index = 0
                counts = Counter()
                for row in ds:
                    counts["seen"] += 1
                    ordinal = row["source_ordinal"]
                    source_id = str(row.get("_id") or row.get("id") or ordinal)
                    tid = f"{domain}:{split}:{source_id}"
                    aliases = {source_id, tid, f"{domain}:{source_id}"}
                    aliases |= (
                        {f"hp_{source_id}"} if domain == "hotpotqa"
                        else {f"2wiki_{source_id}"} if domain == "twowiki"
                        else {f"gsm8k_{ordinal}", f"gsm8k:{ordinal}"}
                    )
                    q = str(row.get("question", "")).strip()
                    qh = question_hash(q)
                    if aliases & old_ids or qh in old_q:
                        counts["historical_excluded"] += 1
                        continue
                    if tid in used_ids or qh in used_q:
                        counts["duplicate_excluded"] += 1
                        continue
                    ctx = context_text(row, domain)
                    gold = str(row.get("answer", "")).strip()
                    if not q or not gold or (domain != "gsm8k" and not ctx):
                        counts["invalid_excluded"] += 1
                        continue
                    pool = destinations[dest_index]
                    pools[pool].append({
                        "task_id": tid,
                        "domain": domain,
                        "subtask": "arithmetic" if domain == "gsm8k" else str(row.get("type", "unknown")),
                        "question": q,
                        "context": ctx,
                        "gold_answer": gold,
                        "split": pool,
                        "metadata": {
                            "source_id": source_id,
                            "source_split": split,
                            "source_ordinal": ordinal,
                            "question_sha256": qh,
                            "context_sha256": hashlib.sha256(ctx.encode()).hexdigest(),
                        },
                    })
                    used_ids.add(tid)
                    used_q.add(qh)
                    counts["accepted"] += 1
                    if sum(t["domain"] == domain for t in pools[pool]) == COUNTS[pool]:
                        dest_index += 1
                        if dest_index == len(destinations):
                            break
                audits[f"{domain}/{split}"] = dict(counts)

        ids = {p: [t["task_id"] for t in rows] for p, rows in pools.items()}
        groups = {g: ids for g in GROUPS}
        audit = validate_pool_contract(groups, ledger["task_ids"], formal=True)
        sealed = {t["task_id"]: t["gold_answer"] for t in pools["final"]}
        raw_tasks = {
            p: [{**t, "gold_answer": ""} if p == "final" else t for t in rows]
            for p, rows in pools.items()
        }
        manifest = {
            "seed": 20261202,
            "sources": sources_meta,
            "groups": groups,
            **audit,
            "exclusions": audits,
            "tasks_sha256": canonical_hash(raw_tasks),
            "final_gold_sha256": canonical_hash(sealed),
            "matches_qwen_pool_sha256": (audit["pool_id_sha256"]["B0"] == EXPECTED_POOL_SHA),
            "expected_qwen_pool_sha256": EXPECTED_POOL_SHA,
        }
        write_json(DATA_DIR / "EXPOSURE_LEDGER.json", ledger)
        write_json(tasks_path, raw_tasks)
        write_json(sealed_path, sealed)
        write_json(manifest_path, manifest)

    pool_sha = manifest["pool_id_sha256"]["B0"]
    update_status(
        "stage0_data",
        f"Data frozen: pool_sha={pool_sha[:12]} matches_qwen={pool_sha == EXPECTED_POOL_SHA}",
        6,
        6,
        {"pool_id_sha256": pool_sha, "matches_qwen": pool_sha == EXPECTED_POOL_SHA},
    )
    typed = {
        p: [TaskExample(**row) for row in rows]
        for p, rows in raw_tasks.items()
    }
    return typed, sealed, manifest


def evaluate_policy_by_domain(
    runner: LocalLogitsTaskRunner,
    tasks: list[TaskExample],
    policy_id: str,
    system_prompt: str,
    post_rules_code: str,
    batch_size: int = 4,
) -> list[RolloutRecord]:
    """Run domain-grouped FP16 batched inference with per-domain token caps + post_rules."""
    by_dom: dict[str, list[tuple[int, TaskExample]]] = defaultdict(list)
    for idx, t in enumerate(tasks):
        by_dom[t.domain].append((idx, t))

    raw_ordered: list[RolloutRecord | None] = [None] * len(tasks)
    for dom, items in by_dom.items():
        dom_tasks = [t for _, t in items]
        lim = DOMAIN_LIMITS.get(dom, 256)
        cur_bs = batch_size
        while True:
            try:
                dom_recs = runner.run_batch(
                    dom_tasks,
                    system_prompt=system_prompt,
                    policy_id=policy_id,
                    max_new_tokens=lim,
                    batch_size=cur_bs,
                )
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"[OOM-fallback] {policy_id}/{dom}: reducing batch_size -> {cur_bs}", flush=True)
        torch.cuda.empty_cache()
        for (orig_idx, _), rec in zip(items, dom_recs):
            raw_ordered[orig_idx] = rec

    raw_list: list[RolloutRecord] = [r for r in raw_ordered if r is not None]
    rows = [{"answer": r.raw_output, "question": t.question, "context": t.context} for r, t in zip(raw_list, tasks)]
    outputs = apply_post_rules(post_rules_code, rows)["outputs"]
    rules_sha = hashlib.sha256(post_rules_code.encode()).hexdigest()

    final_records: list[RolloutRecord] = []
    for rec, answer in zip(raw_list, outputs):
        em, f1, extracted = score_prediction(rec.domain, answer, rec.gold_answer)
        final_records.append(
            replace(
                rec,
                em=em,
                f1=f1,
                extracted_answer=extracted,
                metadata={
                    **rec.metadata,
                    "post_rules_output": answer,
                    "raw_extracted_answer": rec.extracted_answer,
                    "post_rules_sha256": rules_sha,
                },
            )
        )
    return final_records


def run_batch_preflight(runner: LocalLogitsTaskRunner, dev_tasks: list[TaskExample]) -> int:
    pf_path = OUT_DIR / "preflight" / "batch_equivalence.json"
    if pf_path.exists():
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        return int(pf["selected_batch_size"])

    # 4 tasks per domain = 12 tasks
    subset = []
    for dom in ("hotpotqa", "twowiki", "gsm8k"):
        subset.extend([t for t in dev_tasks if t.domain == dom][:4])

    update_status("stage1_preflight", "Running FP16 batch=1 vs batch=4 equivalence check on 12 tasks", 0, 2)
    # Short warmup
    runner.run_batch(subset[:2], BASE_PROMPT, "warmup", max_new_tokens=32, batch_size=2)

    t0 = time.time()
    r1 = evaluate_policy_by_domain(runner, subset, "pf_b1", BASE_PROMPT, "AUDIT_RULES = []\n", batch_size=1)
    dt1 = time.time() - t0
    update_status("stage1_preflight", f"batch=1 done in {dt1:.1f}s; running batch=4", 1, 2)

    t1 = time.time()
    r4 = evaluate_policy_by_domain(runner, subset, "pf_b4", BASE_PROMPT, "AUDIT_RULES = []\n", batch_size=4)
    dt4 = time.time() - t1

    matches = sum(a.extracted_answer == b.extracted_answer for a, b in zip(r1, r4))
    match_rate = matches / len(subset)
    mae_h = sum(abs(a.answer_span_entropy - b.answer_span_entropy) for a, b in zip(r1, r4)) / len(subset)
    passed = (match_rate >= 0.90) and (mae_h < 0.005)
    selected_bs = 4 if passed else 1
    pf = {
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "dtype": "float16",
        "entropy_dtype": "float32",
        "num_tasks": len(subset),
        "batch1_sec": round(dt1, 4),
        "batch4_sec": round(dt4, 4),
        "speedup": round(dt1 / max(dt4, 1e-6), 4),
        "answer_match_rate": round(match_rate, 4),
        "answer_span_entropy_mae": round(mae_h, 6),
        "passed": passed,
        "selected_batch_size": selected_bs,
    }
    write_json(pf_path, pf)
    update_status(
        "stage1_preflight",
        f"Preflight done: match={match_rate:.1%}, mae_H={mae_h:.5f}, speedup={pf['speedup']}x -> bs={selected_bs}",
        2,
        2,
        pf,
    )
    return selected_bs


def load_qwen_candidate_pool() -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Return unique policy dict (sha -> policy) and per-seed ordered candidate list."""
    seed_policy = {
        "policy_id": "seed_task",
        "system_prompt": BASE_PROMPT,
        "post_rules_code": "AUDIT_RULES = []\n",
    }
    seed_sha = hashlib.sha256(
        json.dumps({"system_prompt": BASE_PROMPT, "post_rules_code": "AUDIT_RULES = []\n"}, sort_keys=True).encode()
    ).hexdigest()
    unique: dict[str, dict] = {seed_sha: {**seed_policy, "policy_sha": seed_sha}}
    by_seed: dict[str, list[dict]] = {}

    for s in ("43", "44", "45"):
        p = ROOT / f"results/qwen2.5-7b-followup-main-public/seed_{s}/candidates_summary.json"
        rows = json.loads(p.read_text(encoding="utf-8"))
        entries = []
        for r in rows:
            if r.get("status") == "invalid_candidate" or not r.get("policy"):
                continue
            pol = r["policy"]
            sp = pol["system_prompt"]
            rc = pol["post_rules_code"]
            psha = hashlib.sha256(
                json.dumps({"system_prompt": sp, "post_rules_code": rc}, sort_keys=True).encode()
            ).hexdigest()
            if psha not in unique:
                unique[psha] = {
                    "policy_id": r["policy_id"],
                    "system_prompt": sp,
                    "post_rules_code": rc,
                    "policy_sha": psha,
                }
            entries.append({
                "seed": s,
                "policy_id": r["policy_id"],
                "policy_sha": psha,
                "qwen_status": r.get("status"),
            })
        by_seed[s] = entries
    return unique, by_seed


def select_by_rmax_on_dev(
    seed_sha: str,
    dev_by_sha: dict[str, list[RolloutRecord]],
    by_seed: dict[str, list[dict]],
) -> tuple[dict, dict, dict]:
    """Strictly dev-only P0 r_max Pareto selection + A2 gate ablation + A6 acceptance replay."""
    parent_dev = dev_by_sha[seed_sha]
    parent_agg = aggregate_candidate("seed_task", build_paired_deltas(parent_dev, parent_dev))
    r_grid: list[int | str] = [0, 1, 2, 3, 5, 8, "inf"]
    methods = [
        "B1_MeanScore",
        "B2_MeanEntropy",
        "B3_CVaR",
        "B3_MeanStd",
        "B3_WorstDomain",
        "Full_RiskComposite_beta0.25",
    ]

    # Precompute dev deltas & aggregations for each candidate opportunity
    cand_evals_by_seed: dict[str, list[dict]] = {}
    all_deltas_list: list[tuple[str, str, list]] = []
    a6_rows = []
    seen_shas = set()

    for s, entries in by_seed.items():
        s_list = []
        for e in entries:
            psha = e["policy_sha"]
            deltas = build_paired_deltas(parent_dev, dev_by_sha[psha])
            agg = aggregate_candidate(e["policy_id"], deltas, cvar_alpha=0.25, std_lambda=1.0)
            s_list.append({"policy_id": e["policy_id"], "policy_sha": psha, "agg": agg, "deltas": deltas})
            all_deltas_list.append((s, e["policy_id"], deltas))
            # A6 acceptance check
            worst_ok = agg.worst_domain_em >= parent_agg.worst_domain_em - 0.025
            net_pos = agg.improvements > agg.regressions
            a6_rows.append({
                "seed": s,
                "policy_id": e["policy_id"],
                "policy_sha": psha,
                "unique_first": psha not in seen_shas,
                "regressions": agg.regressions,
                "improvements": agg.improvements,
                "mean_em": agg.mean_em,
                "worst_domain_em": agg.worst_domain_em,
                "default_accept_r0": bool(agg.regressions == 0 and net_pos and worst_ok),
                "gate_off_accept": bool(net_pos and worst_ok),
                "score_only_accept": bool(agg.mean_em > parent_agg.mean_em),
            })
            seen_shas.add(psha)
        cand_evals_by_seed[s] = s_list

    # P0 r_max selection (strictly on dev)
    selections: dict[str, dict[str, dict[str, dict]]] = {}
    for r_val in r_grid:
        r_key = str(r_val)
        selections[r_key] = {}
        for m in methods:
            selections[r_key][m] = {}
            for s, s_list in cand_evals_by_seed.items():
                eligible = []
                for item in s_list:
                    agg = item["agg"]
                    reg_ok = True if r_val == "inf" else (agg.regressions <= int(r_val))
                    worst_ok = agg.worst_domain_em >= parent_agg.worst_domain_em - 0.025
                    net_ok = agg.improvements > agg.regressions
                    if reg_ok and worst_ok and net_ok:
                        eligible.append(item)
                if not eligible:
                    selections[r_key][m][s] = {"policy_id": "seed_task", "policy_sha": seed_sha}
                else:
                    def score_fn(it):
                        a = it["agg"]
                        if m == "B1_MeanScore":
                            return (a.b1_mean_score, -a.regressions)
                        if m == "B2_MeanEntropy":
                            return (a.b2_neg_mean_entropy, a.mean_em)
                        if m == "B3_CVaR":
                            return (a.b3_neg_cvar_delta_h, a.mean_em)
                        if m == "B3_MeanStd":
                            return (a.b3_neg_mean_std_h, a.mean_em)
                        if m == "B3_WorstDomain":
                            return (a.b3_neg_worst_domain_delta_h, a.mean_em)
                        return (a.mean_em - 0.25 * a.cvar_delta_entropy, -a.regressions)

                    best = max(eligible, key=score_fn)
                    selections[r_key][m][s] = {"policy_id": best["policy_id"], "policy_sha": best["policy_sha"]}

    # Also add unconstrained B0, B1_unconstrained, B2_unconstrained (exact analog of main table!)
    unconstrained = {"B0": {}, "B1_unconstrained": {}, "B2_unconstrained": {}}
    for s, s_list in cand_evals_by_seed.items():
        unconstrained["B0"][s] = {"policy_id": "seed_task", "policy_sha": seed_sha}
        all_plus_seed = [{"policy_id": "seed_task", "policy_sha": seed_sha, "agg": parent_agg}] + s_list
        b1 = max(all_plus_seed, key=lambda it: it["agg"].b1_mean_score)
        b2 = max(all_plus_seed, key=lambda it: it["agg"].b2_neg_mean_entropy)
        unconstrained["B1_unconstrained"][s] = {"policy_id": b1["policy_id"], "policy_sha": b1["policy_sha"]}
        unconstrained["B2_unconstrained"][s] = {"policy_id": b2["policy_id"], "policy_sha": b2["policy_sha"]}

    # A2 Label-free Dual-Signal Gate Ablation across k
    ks = [4, 6, 8, 12, 16, 20, 24]
    a2_summary: dict[str, dict] = {}
    for k in ks:
        tot_reg = 0
        caught_by_arm = defaultdict(float)
        err_prec_num = defaultdict(int)
        err_prec_den = defaultdict(int)
        for s, pid, deltas in all_deltas_list:
            ab = evaluate_gate_ablation(deltas, budget_k=k, spike_threshold=0.05, random_trials=200, seed=20261202)
            tot_reg += ab["total_regressions"]
            for arm in ("parent_weighted_dual", "spike_only", "confident_disagreement_only", "v1_unweighted_dual", "random"):
                caught_by_arm[arm] += ab[arm]["caught_regressions"]
                if arm != "random" and ab[arm]["selected"] > 0 and ab[arm]["precision_on_errors"] is not None:
                    err_prec_num[arm] += round(ab[arm]["precision_on_errors"] * ab[arm]["selected"])
                    err_prec_den[arm] += ab[arm]["selected"]
        a2_summary[f"k={k}"] = {
            "total_regressions_across_18_cands": tot_reg,
            "arms": {
                arm: {
                    "micro_recall": round(caught_by_arm[arm] / tot_reg, 4) if tot_reg > 0 else None,
                    "caught_total": round(caught_by_arm[arm], 2),
                    "error_precision": (
                        round(err_prec_num[arm] / err_prec_den[arm], 4) if err_prec_den[arm] > 0 else None
                    ),
                }
                for arm in ("parent_weighted_dual", "spike_only", "confident_disagreement_only", "v1_unweighted_dual", "random")
            },
        }

    a6_summary = {
        "total_evaluated_candidates": len(a6_rows),
        "default_r0_accepted": sum(r["default_accept_r0"] for r in a6_rows),
        "gate_off_accepted": sum(r["gate_off_accept"] for r in a6_rows),
        "gate_off_extra_bad_accepted": sum(r["gate_off_accept"] and r["regressions"] > 0 for r in a6_rows),
        "score_only_bad_accepted": sum(r["score_only_accept"] and r["regressions"] > 0 for r in a6_rows),
        "rows": a6_rows,
    }
    return {"by_rmax": selections, "unconstrained": unconstrained}, a2_summary, a6_summary


def paired_bootstrap_ci(
    base_records: list[RolloutRecord],
    seed_records_list: list[list[RolloutRecord]],
    n_boot: int = 10000,
    seed: int = 20261202,
) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    by_dom_idx: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(base_records):
        by_dom_idx[r.domain].append(i)
    doms = sorted(by_dom_idx.keys())
    base_ems = [r.em for r in base_records]
    cand_ems_avg = [
        sum(sr[i].em for sr in seed_records_list) / len(seed_records_list)
        for i in range(len(base_records))
    ]
    macro_diffs = []
    worst_diffs = []
    for _ in range(n_boot):
        b_dom_means = []
        c_dom_means = []
        for d in doms:
            idxs = by_dom_idx[d]
            sample = rng.choices(idxs, k=len(idxs))
            b_dom_means.append(sum(base_ems[i] for i in sample) / len(sample))
            c_dom_means.append(sum(cand_ems_avg[i] for i in sample) / len(sample))
        macro_diffs.append(sum(c_dom_means) / len(doms) - sum(b_dom_means) / len(doms))
        worst_diffs.append(min(c_dom_means) - min(b_dom_means))
    macro_diffs.sort()
    worst_diffs.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    return [round(macro_diffs[lo], 4), round(macro_diffs[hi], 4)], [round(worst_diffs[lo], 4), round(worst_diffs[hi], 4)]


def summarize_final_group(
    base_final: list[RolloutRecord],
    per_seed_final: dict[str, list[RolloutRecord]],
) -> dict:
    seeds = sorted(per_seed_final.keys())
    macro_ems, worst_ems, regs, imps, noninc_regs = [], [], [], [], []
    dom_ems_acc = defaultdict(list)
    dom_f1s_acc = defaultdict(list)
    for s in seeds:
        recs = per_seed_final[s]
        deltas = build_paired_deltas(base_final, recs)
        agg = aggregate_candidate(f"seed_{s}", deltas)
        macro_ems.append(agg.mean_em)
        worst_ems.append(agg.worst_domain_em)
        regs.append(agg.regressions)
        imps.append(agg.improvements)
        noninc_regs.append(sum(1 for d in deltas if d.outcome_bucket == "regressed" and d.delta_entropy <= 0.0))
        for dom in ("hotpotqa", "twowiki", "gsm8k"):
            drecs = [r for r in recs if r.domain == dom]
            dom_ems_acc[dom].append(sum(r.em for r in drecs) / len(drecs))
            dom_f1s_acc[dom].append(sum(r.f1 for r in drecs) / len(drecs))

    def mean_sd(xs):
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
        return round(m, 4), round(sd, 4)

    m_em, sd_em = mean_sd(macro_ems)
    w_em, sd_w = mean_sd(worst_ems)
    ci_macro, ci_worst = paired_bootstrap_ci(base_final, [per_seed_final[s] for s in seeds])
    return {
        "macro_em_mean": m_em,
        "macro_em_sd": sd_em,
        "worst_domain_em_mean": w_em,
        "worst_domain_em_sd": sd_w,
        "hotpot_em": round(sum(dom_ems_acc["hotpotqa"]) / len(seeds), 4),
        "twowiki_em": round(sum(dom_ems_acc["twowiki"]) / len(seeds), 4),
        "gsm8k_em": round(sum(dom_ems_acc["gsm8k"]) / len(seeds), 4),
        "hotpot_f1": round(sum(dom_f1s_acc["hotpotqa"]) / len(seeds), 4),
        "twowiki_f1": round(sum(dom_f1s_acc["twowiki"]) / len(seeds), 4),
        "regressions_mean": round(sum(regs) / len(seeds), 2),
        "improvements_mean": round(sum(imps) / len(seeds), 2),
        "nonincreasing_entropy_regressions_mean": round(sum(noninc_regs) / len(seeds), 2),
        "macro_em_diff_ci95": ci_macro,
        "worst_domain_diff_ci95": ci_worst,
    }


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = ensure_model()
    pools, sealed_gold, manifest = ensure_frozen_data()
    dev_tasks = pools["dev_task"]
    final_tasks = [replace(t, gold_answer=sealed_gold[t.task_id]) for t in pools["final"]]

    unique_policies, by_seed = load_qwen_candidate_pool()
    seed_sha = next(k for k, v in unique_policies.items() if v["policy_id"] == "seed_task")

    device_str = pick_best_cuda_device(min_free_gib=20.0)
    update_status("stage1_load", f"Loading Meta-Llama-3-8B-Instruct (FP16) on {device_str} from {model_dir}")
    runner = LocalLogitsTaskRunner(model_dir, device=device_str, dtype=torch.float16)
    runner.model_id = "llama3-8b"
    batch_size = run_batch_preflight(runner, dev_tasks)

    # Stage 2: Dev evaluation (checkpointed per unique policy)
    dev_ckpt_dir = OUT_DIR / "checkpoints" / "dev"
    dev_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev_by_sha: dict[str, list[RolloutRecord]] = {}
    pol_items = list(unique_policies.items())
    for idx, (psha, pol) in enumerate(pol_items, 1):
        ckpt = dev_ckpt_dir / f"{psha}.json"
        if ckpt.exists():
            raw = json.loads(ckpt.read_text(encoding="utf-8"))
            dev_by_sha[psha] = [RolloutRecord(**r) for r in raw]
            update_status("stage2_dev", f"Loaded cached dev for {pol['policy_id']}", idx, len(pol_items))
            continue
        t0 = time.time()
        update_status("stage2_dev", f"Running dev (120 tasks) for {pol['policy_id']}", idx - 1, len(pol_items))
        recs = evaluate_policy_by_domain(
            runner, dev_tasks, pol["policy_id"], pol["system_prompt"], pol["post_rules_code"], batch_size=batch_size
        )
        write_json(ckpt, [r.to_dict() for r in recs])
        dev_by_sha[psha] = recs
        em = sum(r.em for r in recs) / len(recs)
        update_status(
            "stage2_dev",
            f"Finished dev {pol['policy_id']} EM={em:.3f} in {time.time()-t0:.1f}s",
            idx,
            len(pol_items),
        )

    # Stage 3: Dev-only selection & A2/A6 offline ablations (FREEZE BEFORE FINAL!)
    update_status("stage3_select", "Computing dev-only P0 r_max selections, A2 gate ablation, A6 replay")
    selections, a2_summary, a6_summary = select_by_rmax_on_dev(seed_sha, dev_by_sha, by_seed)
    write_json(OUT_DIR / "selection_by_rmax.before-final.json", selections)
    write_json(OUT_DIR / "A2_gate_summary.json", a2_summary)
    write_json(OUT_DIR / "A6_acceptance.json", a6_summary)

    # Collect all unique policy_shas selected across unconstrained + r_max grid
    needed_final_shas: list[str] = [seed_sha]
    for grp in selections["unconstrained"].values():
        for info in grp.values():
            if info["policy_sha"] not in needed_final_shas:
                needed_final_shas.append(info["policy_sha"])
    for r_dict in selections["by_rmax"].values():
        for m_dict in r_dict.values():
            for info in m_dict.values():
                if info["policy_sha"] not in needed_final_shas:
                    needed_final_shas.append(info["policy_sha"])

    # Stage 4: Final 600-task evaluation (checkpointed per unique selected policy)
    final_ckpt_dir = OUT_DIR / "checkpoints" / "final"
    final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_by_sha: dict[str, list[RolloutRecord]] = {}
    for idx, psha in enumerate(needed_final_shas, 1):
        pol = unique_policies[psha]
        ckpt = final_ckpt_dir / f"{psha}.json"
        if ckpt.exists():
            raw = json.loads(ckpt.read_text(encoding="utf-8"))
            final_by_sha[psha] = [RolloutRecord(**r) for r in raw]
            update_status("stage4_final", f"Loaded cached final (600 tasks) for {pol['policy_id']}", idx, len(needed_final_shas))
            continue
        t0 = time.time()
        update_status("stage4_final", f"Running final (600 tasks) for {pol['policy_id']}", idx - 1, len(needed_final_shas))
        recs = evaluate_policy_by_domain(
            runner, final_tasks, pol["policy_id"], pol["system_prompt"], pol["post_rules_code"], batch_size=batch_size
        )
        write_json(ckpt, [r.to_dict() for r in recs])
        final_by_sha[psha] = recs
        em = sum(r.em for r in recs) / len(recs)
        update_status(
            "stage4_final",
            f"Finished final {pol['policy_id']} EM={em:.3f} in {time.time()-t0:.1f}s",
            idx,
            len(needed_final_shas),
        )

    # Summarize all results
    base_final = final_by_sha[seed_sha]
    unconstrained_summary = {}
    for arm, seed_map in selections["unconstrained"].items():
        unconstrained_summary[arm] = summarize_final_group(
            base_final, {s: final_by_sha[info["policy_sha"]] for s, info in seed_map.items()}
        )

    pareto_summary = {}
    tex_lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Method & $r_{\max}$ & Macro EM & Worst EM & Regressions & Improvements & NonInc-H Reg \\",
        r"\hline",
    ]
    for r_key, m_map in selections["by_rmax"].items():
        pareto_summary[r_key] = {}
        for m_name, seed_map in m_map.items():
            st = summarize_final_group(
                base_final, {s: final_by_sha[info["policy_sha"]] for s, info in seed_map.items()}
            )
            pareto_summary[r_key][m_name] = st
            m_esc = m_name.replace("_", "\\_")
            tex_lines.append(
                f"{m_esc} & {r_key} & {st['macro_em_mean']*100:.2f} & "
                f"{st['worst_domain_em_mean']*100:.2f} & {st['regressions_mean']:.2f} & "
                f"{st['improvements_mean']:.2f} & {st['nonincreasing_entropy_regressions_mean']:.2f} \\\\"
            )
    tex_lines += [r"\hline", r"\end{tabular}"]
    (OUT_DIR / "pareto_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    full_summary = {
        "model": "Meta-Llama-3-8B-Instruct",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "pool_id_sha256": manifest["pool_id_sha256"]["B0"],
        "matches_qwen_pool_sha256": manifest["pool_id_sha256"]["B0"] == EXPECTED_POOL_SHA,
        "batch_size": batch_size,
        "num_unique_dev_policies": len(unique_policies),
        "num_unique_final_policies": len(needed_final_shas),
        "unconstrained_main": unconstrained_summary,
        "pareto_by_rmax": pareto_summary,
        "A2_k12": a2_summary.get("k=12"),
        "A6_summary": {k: v for k, v in a6_summary.items() if k != "rows"},
        "total_wall_seconds": round(time.time() - t_all, 1),
    }
    write_json(OUT_DIR / "summary.json", full_summary)

    # Write concise Chinese report
    b0 = unconstrained_summary["B0"]
    b1 = unconstrained_summary["B1_unconstrained"]
    b2 = unconstrained_summary["B2_unconstrained"]
    r2_full = pareto_summary["2"]["Full_RiskComposite_beta0.25"]
    a2_12 = a2_summary["k=12"]["arms"]
    report_lines = [
        "# Meta-Llama-3-8B-Instruct 跨模型底座复现报告",
        "",
        f"- 模型：`{MODEL_REPO}`（revision `{MODEL_REV}`），FP16 推理 + FP32 全词表精确 Shannon 熵，`batch_size={batch_size}`。",
        f"- 题库：`pool_id_sha256 = {manifest['pool_id_sha256']['B0']}`（与 Qwen2.5-7B 一致：{manifest['pool_id_sha256']['B0'] == EXPECTED_POOL_SHA}），最终封存 600 题（HotpotQA/2Wiki/GSM8K 各 200）。",
        f"- 总耗时：{full_summary['total_wall_seconds']} 秒（0 API 调用）。",
        "",
        "## 1. 600 题最终测试主结果（3 种子均值）",
        "",
        "| 方法 | Hotpot EM | 2Wiki EM | GSM8K EM | Macro EM 均值±SD | 最差域 EM | 改善均值 | 退步均值 | 熵不升退步均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| B0 (No-RSI) | {b0['hotpot_em']*100:.2f}% | {b0['twowiki_em']*100:.2f}% | {b0['gsm8k_em']*100:.2f}% | {b0['macro_em_mean']*100:.2f}±{b0['macro_em_sd']*100:.2f}% | {b0['worst_domain_em_mean']*100:.2f}% | {b0['improvements_mean']:.2f} | {b0['regressions_mean']:.2f} | {b0['nonincreasing_entropy_regressions_mean']:.2f} |",
        f"| B1 (Mean-Score) | {b1['hotpot_em']*100:.2f}% | {b1['twowiki_em']*100:.2f}% | {b1['gsm8k_em']*100:.2f}% | {b1['macro_em_mean']*100:.2f}±{b1['macro_em_sd']*100:.2f}% | {b1['worst_domain_em_mean']*100:.2f}% | {b1['improvements_mean']:.2f} | {b1['regressions_mean']:.2f} | {b1['nonincreasing_entropy_regressions_mean']:.2f} |",
        f"| B2 (Mean-Entropy) | {b2['hotpot_em']*100:.2f}% | {b2['twowiki_em']*100:.2f}% | {b2['gsm8k_em']*100:.2f}% | {b2['macro_em_mean']*100:.2f}±{b2['macro_em_sd']*100:.2f}% | {b2['worst_domain_em_mean']*100:.2f}% | {b2['improvements_mean']:.2f} | {b2['regressions_mean']:.2f} | {b2['nonincreasing_entropy_regressions_mean']:.2f} |",
        f"| Full (r_max=2, β=0.25) | {r2_full['hotpot_em']*100:.2f}% | {r2_full['twowiki_em']*100:.2f}% | {r2_full['gsm8k_em']*100:.2f}% | {r2_full['macro_em_mean']*100:.2f}±{r2_full['macro_em_sd']*100:.2f}% | {r2_full['worst_domain_em_mean']*100:.2f}% | {r2_full['improvements_mean']:.2f} | {r2_full['regressions_mean']:.2f} | {r2_full['nonincreasing_entropy_regressions_mean']:.2f} |",
        "",
        "## 2. A2 无标签双信号门控消融（k=12，10% 预算）",
        "",
        f"- 完整 V2 (`parent_weighted_dual`) 退步召回：**{(a2_12['parent_weighted_dual']['micro_recall'] or 0.0)*100:.2f}%**",
        f"- 仅熵暴涨 (`spike_only`)：**{(a2_12['spike_only']['micro_recall'] or 0.0)*100:.2f}%**",
        f"- 仅低熵变脸 (`confident_disagreement_only`)：**{(a2_12['confident_disagreement_only']['micro_recall'] or 0.0)*100:.2f}%**",
        f"- V1 无加权 (`v1_unweighted_dual`)：**{(a2_12['v1_unweighted_dual']['micro_recall'] or 0.0)*100:.2f}%**",
        f"- 同预算随机抽查 (`random`)：**{(a2_12['random']['micro_recall'] or 0.0)*100:.2f}%**",
        "",
        "## 3. A6 逐题退步门槛重放",
        "",
        f"- 默认 r=0 通过：{a6_summary['default_r0_accepted']}；去逐题门槛额外放行带退步候选：{a6_summary['gate_off_extra_bad_accepted']}；score-only 放行带退步候选：{a6_summary['score_only_bad_accepted']}。",
    ]
    (OUT_DIR / "REPORT_CN.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    write_json(OUT_DIR / "COMPLETED.json", {"completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "total_sec": full_summary["total_wall_seconds"]})
    update_status("completed", "ALL STAGES COMPLETED SUCCESSFULLY!", 1, 1, {"total_sec": full_summary["total_wall_seconds"]})


if __name__ == "__main__":
    main()
