"""Zero-API source, response identity, budget, credential and legacy protection audit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(repo, smoke):
    repo, smoke = Path(repo), Path(smoke)
    run = smoke / "matpool_round_20261209"
    freeze = json.loads((smoke / "pre_api_source_freeze.json").read_text())
    metadata_paths = [path for path in freeze["sources"] if Path(path).name.startswith("._")]
    source_mismatches = [path for path, expected in freeze["sources"].items()
                         if path not in metadata_paths and
                         (not (repo / path).exists() or sha(repo / path) != expected)]
    budget = json.loads((run / "api/api_budget.json").read_text())
    receipts = json.loads((run / "usage_receipt.json").read_text())
    candidate_mismatches = []
    candidates = json.loads((run / "candidates_pool.json").read_text())
    for entry in candidates:
        paths = list((run / "api").glob("call_*_" + entry["purpose"] + "/response_raw.json"))
        if len(paths) != 1:
            candidate_mismatches.append(entry["policy_id"] + ":receipt")
            continue
        raw = json.loads(paths[0].read_text())
        obj = json.loads(raw["choices"][0]["message"]["content"])
        if obj != entry.get("model_json_unmodified"):
            candidate_mismatches.append(entry["policy_id"] + ":json")
        if "policy" in entry and any(entry["policy"][key] != obj[key] for key in obj):
            candidate_mismatches.append(entry["policy_id"] + ":policy")
    # Locate by purpose rather than assuming a repair always used call 2.
    meta_paths = list((run / "api").glob("call_*_meta_self_update/response_raw.json"))
    meta_obj = json.loads(json.loads(meta_paths[0].read_text())["choices"][0]["message"]["content"])
    meta_exact = (run / "meta_candidate.py").read_text() == meta_obj["meta_policy_code"]
    meta_state = json.loads((run / "meta_self_update.json").read_text())
    active_source = (run / "meta_candidate.py") if meta_state["promoted"] else (run / "meta_seed.py")
    active_exact = (run / "meta_policy_next.py").read_bytes() == active_source.read_bytes()
    scan_roots = [repo / "research/verifiable_rsi_v2", repo / "tests/test_verifiable_rsi_v2.py",
                  repo / "scripts/audit_verifiable_rsi_v2.py", repo / "scripts/prepare_course_benchmarks.py", smoke]
    secret_hits = []
    scanned = set()
    pattern = re.compile(rb"sk-[A-Za-z0-9_-]{24,}|(?i:authorization)\s*[:=]\s*[\"']?(?i:bearer)\s+[A-Za-z0-9_-]{20,}")
    for root in scan_roots:
        for path in ([root] if root.is_file() else root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".png", ".pyc"}:
                continue
            if path in scanned:
                continue
            scanned.add(path)
            if pattern.search(path.read_bytes()):
                secret_hits.append(str(path.relative_to(repo)))
    legacy = repo / "docs/demo_archive/originals-1ad8a37.json"
    legacy_mismatches = []
    protected_count = 0
    if legacy.exists():
        protected = json.loads(legacy.read_text())["files"]
        protected_count = len(protected)
        legacy_mismatches = [path for path, expected in protected.items()
                             if not (repo / path).is_file() or sha(repo / path) != expected]
    hashes = json.loads((run / "run_config.json").read_text())["pool_id_sha256"]
    result = {"api_calls": len(budget["attempts"]), "api_cap": budget["max_api_calls"],
              "usage_attempts_agree": len(budget["attempts"]) == receipts["actual_api_calls"] == len(receipts["receipts"]),
              "all_group_pool_hashes_equal": len(set(hashes.values())) == 1,
              "source_mismatches": source_mismatches, "ignored_macos_metadata_files": metadata_paths,
              "candidate_response_mismatches": candidate_mismatches,
              "meta_candidate_source_exact": meta_exact, "active_meta_source_exact": active_exact,
              "secret_scan_files": len(scanned), "secret_hits": secret_hits,
              "historical_protected_files": protected_count, "historical_mismatches": legacy_mismatches,
              "final_gold_read": json.loads((run / "smoke_report.json").read_text())["final_gold_read"]}
    result["passed"] = (len(budget["attempts"]) <= 6 and result["usage_attempts_agree"]
                        and result["all_group_pool_hashes_equal"] and not source_mismatches
                        and not candidate_mismatches and meta_exact and active_exact and not secret_hits
                        and not legacy_mismatches and not result["final_gold_read"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=".")
    p.add_argument("--smoke", default="results/verifiable-rsi-v2-smoke")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    report = audit(args.repo, args.smoke)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
