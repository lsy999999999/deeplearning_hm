"""Audit costs, model-input boundaries, replays, and a posthoc citation probe."""
import argparse
import asyncio
import json
from pathlib import Path

from run_evidence_selection import ROOT, UPSTREAM, MODULE, replay
from run_upstream_diagnosis import digest, dump, load_module


def audit(output):
    prior = json.loads((UPSTREAM / "freeze.json").read_text())
    for name, sha in prior["controller_files"].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError("Scoring/controller dependency changed")
    checked = asyncio.run(replay(output))
    inputs = []
    for path in sorted((output / "api").glob("*.request.json")):
        request = json.loads(path.read_text())
        prompt = request["messages"][0]["content"]
        data = json.loads(prompt.split("\nDATA:\n", 1)[1])
        allowed = {"question", "context", "draft", "candidates", "proposal"}
        if set(data) - allowed or not {"question", "context", "draft", "candidates"} <= set(data):
            raise ValueError("Unexpected model input fields")
        inputs.append(path.name)
    receipts = [json.loads(p.read_text()) for p in sorted((output / "api").glob("*.receipt.json"))]
    if len(receipts) != len(inputs):
        raise ValueError("Incomplete request accounting; do not invent missing cost")
    summary = json.loads((output / "summary.json").read_text())
    usage = {key: sum(r["response"]["usage"][key] for r in receipts) for key in ["prompt_tokens", "completion_tokens", "total_tokens"]}
    if len(inputs) != summary["api_requests"] or usage["total_tokens"] != summary["reported_tokens"]:
        raise ValueError("Cost differs from run summary")
    # The newly recovered case was blocked by quotation coverage, not by a
    # successful semantic critic. Preserve that distinction explicitly.
    row = json.loads((output / "observed/5ae347fb5542992e3233c368.json").read_text())
    event = next(e for e in row["events"] if e["kind"] == "person_subset_decision")
    proposal = event["proposal"]
    missing = [r["name"] for r in proposal.get("decisions", []) if r["name"].casefold() not in r["quote"].casefold()]
    cases = json.loads((output / "cases.sealed.json").read_text())
    task = next(c["task"] for c in cases if c["id"] == row["task_id"])
    revised = json.loads(json.dumps(proposal))
    full_paragraph = next(line for line in task["context"].splitlines() if line.startswith("Chuck Schumer:"))
    for decision in revised["decisions"]:
        if decision["name"] in missing:
            decision["quote"] = full_paragraph
    module = load_module((output / "candidate" / MODULE).resolve())
    admitted = module._selection_warrant(revised, event["candidates"], task["context"])
    return {"api_requests_during_audit": 0, "replay": checked,
            "audit_driver_sha256": digest(Path(__file__).read_bytes()),
            "no_reference_or_score_fields_in_new_model_inputs": True,
            "new_request_count": len(inputs), "usage": usage,
            "cached_input_tokens_already_included": sum(r["response"]["usage"].get("prompt_cache_hit_tokens", 0) for r in receipts),
            "provider_seconds": sum(r["seconds"] for r in receipts),
            "response_models": sorted({r["response"]["model"] for r in receipts}),
            "recovered_case_block_reason": {"missing_exact_candidate_name_in_quote": missing,
                                            "semantic_critic_executed_for_this_case": any(c["purpose"] == "person_subset_verification" for c in row["calls"])},
            "posthoc_exact_quote_probe": {"kind": "development_function_probe_not_model_validation",
                "change": "Replace the kept candidate citation with its full real paragraph; keep selection and reason unchanged",
                "validator_admits": admitted, "dataset_reference": task["expected"],
                "critic_run_on_modified_proposal": False,
                "implication": "Exact quote/candidate coverage does not establish correct question-target inference. The semantic critic remains necessary and untested on this changed negative case."}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    dump(args.output, result)
    print(json.dumps({"replayed": result["replay"]["cases_replayed_twice"], "requests": result["new_request_count"], "tokens": result["usage"]["total_tokens"]}))
