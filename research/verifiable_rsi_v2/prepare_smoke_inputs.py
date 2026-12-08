"""Freeze 36 training-source smoke questions, disjoint four development pools.

Reconstructs only already-exposed historical smoke IDs for the batch check.
No official study final pool is created, opened, or evaluated.
"""
from __future__ import annotations
from itertools import islice
import json
import os
from pathlib import Path
import random

from datasets import load_dataset
from .meta_agent import write_json
from .schemas import TaskExample
from .smoke_study import _format_hotpot_context, _format_twowiki_context
from .data_guard import GROUPS, POOLS, validate_pool_contract, canonical_hash


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    root = Path("results/verifiable-rsi-v2-smoke")
    historical = json.loads((root / "smoke_rollouts.json").read_text())["P0_base"]
    historical_ids = {r["task_id"] for r in historical}
    source_specs = (("hotpotqa", "hotpotqa/hotpot_qa", "distractor", "validation"),
                    ("twowiki", "framolfese/2WikiMultihopQA", "default", "validation"),
                    ("gsm8k", "openai/gsm8k", "main", "test"))
    reconstructed = {}
    pools = {p: [] for p in POOLS}
    provenance = {}
    for domain, dataset, config, historical_split in source_specs:
        # Historical IDs were sampled from these first 120 rows. No new test sampling.
        old_rows = list(islice(load_dataset(dataset, config, split=historical_split, streaming=True), 120))
        for idx, row in enumerate(old_rows):
            tid = ("hp_" + str(row["id"]) if domain == "hotpotqa" else
                   "2wiki_" + str(row.get("_id") or row.get("id") or idx) if domain == "twowiki" else
                   "gsm8k_" + str(idx))
            if tid in historical_ids:
                context = (_format_hotpot_context(row) if domain == "hotpotqa" else
                           _format_twowiki_context(row) if domain == "twowiki" else "")
                reconstructed[tid] = TaskExample(tid, domain, str(row.get("type", "arithmetic")),
                    row["question"], context, str(row["answer"]), "historical_smoke").to_dict()
        print("Reconstructed historical", domain, flush=True)
        # Separate train split, fixed first-120 reservoir / fixed random seed.
        train_rows = list(islice(load_dataset(dataset, config, split="train", streaming=True), 120))
        indices = list(range(len(train_rows)))
        random.Random(20261202).shuffle(indices)
        selected = []
        seen = {" ".join(r["question"].casefold().split()) for r in reconstructed.values()}
        for idx in indices:
            row = train_rows[idx]
            q = " ".join(row["question"].casefold().split())
            if q in seen:
                continue
            seen.add(q)
            selected.append((idx, row))
            if len(selected) == 12:
                break
        if len(selected) != 12:
            raise ValueError("Insufficient unique smoke training questions")
        for pos, (idx, row) in enumerate(selected):
            pool = "train_task" if pos < 4 else "train_meta_probe" if pos < 6 else "dev_task" if pos < 10 else "dev_meta_probe"
            native_id = str(row.get("_id") or row.get("id") or idx)
            context = (_format_hotpot_context(row) if domain == "hotpotqa" else
                       _format_twowiki_context(row) if domain == "twowiki" else "")
            task = TaskExample(f"{domain}:train:{native_id}", domain, str(row.get("type", "arithmetic")),
                               row["question"], context, str(row["answer"]), pool,
                               {"dataset": dataset, "config": config, "source_split": "train",
                                "source_index": idx, "context_max_chars": 2400})
            pools[pool].append(task.to_dict())
        provenance[domain] = {"dataset": dataset, "config": config, "source_split": "train",
                              "sample_frame": "first 120 source rows", "seed": 20261202,
                              "scope": "engineering smoke; not the formal randomized benchmark"}
    batch = [reconstructed[r["task_id"]] for r in historical[:12]]
    write_json(root / "batch_tasks.json", batch)
    ids = {p: [r["task_id"] for r in pools[p]] for p in POOLS}
    groups = {g: ids for g in GROUPS}
    ledger_ids = sorted(historical_ids)
    audit = validate_pool_contract(groups, ledger_ids)
    manifest_dir = root / "smoke_frozen_36"
    if manifest_dir.exists():
        raise ValueError("Frozen smoke inputs already exist; do not overwrite")
    write_json(manifest_dir / "tasks.json", pools)
    write_json(manifest_dir / "EXPOSURE_LEDGER.json", {"task_ids": ledger_ids,
        "scope": "historical GPU smoke IDs; official final freezer must use full repository exposure scan"})
    write_json(manifest_dir / "DATA_MANIFEST.json", {"seed": 20261202, "smoke": True,
        "groups": groups, **audit, "tasks_sha256": canonical_hash(pools), "source_provenance": provenance,
        "formal_final_created": False, "split_per_domain": {"train_task": 4, "train_meta_probe": 2,
                                                             "dev_task": 4, "dev_meta_probe": 2, "final": 0}})
    print("Frozen 36 smoke questions; reconstructed first 12 historical batch tasks", flush=True)


if __name__ == "__main__":
    main()
