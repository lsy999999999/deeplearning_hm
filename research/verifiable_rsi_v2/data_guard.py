"""Identical four-pool contract, historical exposure guard and sealed-final access."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

GROUPS = ("B0", "B1", "B2", "B3", "M(fixed)", "M(self)")
POOLS = ("train_task", "train_meta_probe", "dev_task", "dev_meta_probe", "final")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_pool_contract(groups, exposure_ids=(), formal=False):
    if set(groups) != set(GROUPS):
        raise ValueError("All six study groups must be present")
    baseline = None
    hashes = {}
    for name in GROUPS:
        pools = groups[name]
        if set(pools) != set(POOLS):
            raise ValueError("Five named pools (four development pools + final) required")
        ids = {pool: sorted(pools[pool]) for pool in POOLS}
        flat = [tid for values in ids.values() for tid in values]
        if len(flat) != len(set(flat)):
            raise ValueError("Duplicate ID or overlapping pools")
        if set(ids["final"]) & set(exposure_ids):
            raise ValueError("Final IDs intersect historical exposure ledger")
        if baseline is None:
            baseline = ids
        if baseline != ids:
            raise ValueError("All pools must be identical across fixed/self and baselines")
        hashes[name] = canonical_hash(ids)
        if formal:
            # IDs are domain-prefixed; freezing interfaces preserve that provenance.
            for domain in ("hotpotqa", "twowiki", "gsm8k"):
                for pool, n in zip(POOLS, (50, 30, 40, 40, 200)):
                    if sum(t.startswith(domain + ":") for t in ids[pool]) != n:
                        raise ValueError("Formal per-domain pool counts do not match specification")
    return {"pool_id_sha256": hashes, "all_groups_equal": True,
            "final_exposure_overlap": 0, "pool_sizes": {k: len(v) for k, v in baseline.items()}}


def freeze_selection(path, selections, pool_id_sha256):
    value = {"selections": selections, "pool_id_sha256": pool_id_sha256}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents post-final reselection.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    return canonical_hash(value)


def read_final_gold(path, selection_path, expected_selection_sha256, expected_groups=GROUPS):
    selection = json.loads(Path(selection_path).read_text())
    if canonical_hash(selection) != expected_selection_sha256:
        raise ValueError("Selection hash mismatch")
    if set(selection["selections"]) != set(expected_groups):
        raise ValueError("Selections for every group must be frozen before final")
    return json.loads(Path(path).read_text())
