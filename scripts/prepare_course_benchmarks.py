"""Shared freeze interface. No model calls. Does not launch the 1080-question study.

Consumes an offline JSON mapping of five pools to domain-prefixed task objects.
Answers for final are stored only in final_gold_sealed.json, never DATA_MANIFEST.
For the 36-question smoke, --smoke explicitly rejects nonempty final pools.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from research.verifiable_rsi_v2.data_guard import GROUPS, POOLS, validate_pool_contract
from research.verifiable_rsi_v2.meta_agent import write_json


def freeze(source, output, exposure_ids, smoke=False):
    ids = {pool: [row["task_id"] for row in source[pool]] for pool in POOLS}
    groups = {group: ids for group in GROUPS}
    audit = validate_pool_contract(groups, exposure_ids, formal=not smoke)
    if smoke and ids["final"]:
        raise ValueError("Smoke must never contain final tasks")
    # Match normalized questions too, even when their source IDs differ.
    seen = set()
    for pool in POOLS:
        for row in source[pool]:
            question = " ".join(row["question"].casefold().split())
            if question in seen:
                raise ValueError("Duplicate question across frozen pools")
            seen.add(question)
    out = Path(output)
    if (out / "DATA_MANIFEST.json").exists():
        raise ValueError("Refusing to overwrite an existing frozen manifest")
    manifest = {"seed": 20261202, "groups": groups, **audit, "smoke": smoke}
    write_json(out / "final_gold_sealed.json", {r["task_id"]: r["gold_answer"] for r in source["final"]})
    public = {pool: [{k: v for k, v in r.items() if k != "gold_answer" or pool != "final"}
                     for r in source[pool]] for pool in POOLS}
    write_json(out / "tasks.json", public)
    write_json(out / "EXPOSURE_LEDGER.json", {"task_ids": sorted(set(exposure_ids))})
    write_json(out / "DATA_MANIFEST.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exposure-ledger", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ledger = json.loads(Path(args.exposure_ledger).read_text())
    freeze(json.loads(Path(args.source).read_text()), args.output, ledger["task_ids"], args.smoke)
