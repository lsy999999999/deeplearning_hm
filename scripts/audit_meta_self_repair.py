"""Replay the three preserved Meta self-repair stages with zero API calls."""
import argparse
import difflib
import json
import shutil
import tempfile
from pathlib import Path

import run_meta_self_repair as loop
import continue_meta_self_repair as recovery
import refine_meta_task as refinement
from flashrsi.core.snapshot import Snapshot
from run_upstream_diagnosis import apply_edits, decode, digest, dump


def read(path):
    return json.loads(path.read_text())


def audit():
    original = loop.ROOT / "results/meta-self-repair-20261129"
    recovered = loop.ROOT / "results/meta-self-repair-20261129-recovery"
    refined = loop.ROOT / "results/meta-self-repair-20261129-refinement"
    roots = [original, recovered, refined]
    loop.verify(original)
    recovery.verify(recovered)
    refinement.verify(refined)
    cases = read(original / "cases.sealed.json")
    replayed, patches, requests, receipts, groups = {}, {}, [], [], {}
    for root in roots:
        for request_path in sorted((root / "api").glob("*.request.json")):
            request = read(request_path)
            messages_text = json.dumps(request["messages"], ensure_ascii=False)
            for marker in [c["id"] for c in cases if c["split"] == "final"] + ["Nora Vale", "Eli Hart", "Iris Lane", "Leon Marsh", "Jade River", "Copper Hill"]:
                assert marker not in messages_text, (request_path, marker)
            requests.append(request_path)
            receipts.append(read(request_path.with_name(request_path.name.replace(".request.", ".receipt."))))
        with tempfile.TemporaryDirectory(prefix="meta-replay-") as directory:
            temporary = Path(directory)
            shutil.copyfile(root / "cases.sealed.json", temporary / "cases.sealed.json")
            for path in sorted((root / "evaluations").glob("*.json")):
                label, split = path.stem.rsplit("-", 1)
                snap = Snapshot.load(root / "snapshots" / (label + ".json"))
                rows = loop.checked_evaluate(temporary, snap, label, split)
                assert rows == read(path), path
                replayed[str(path.relative_to(loop.ROOT))] = digest(rows)
                by_id = {c["id"]: c for c in cases}
                breakdown = {}
                for row in rows:
                    case = by_id[row["id"]]
                    group = ("recorded_real" if case["mode"] == "recorded_boundary" else
                             "known_paraphrase_probe" if case["id"] == "known-paraphrase-failure" else
                             "new_constructed" if case["id"].startswith("new-control") else "old_constructed")
                    item = breakdown.setdefault(group, {"n": 0, "correct": 0})
                    item["n"] += 1
                    item["correct"] += row["exact_match"]
                groups[str(path.relative_to(loop.ROOT))] = breakdown

    m0 = Snapshot.load(recovered / "snapshots/M0.json")
    m1 = Snapshot.load(recovered / "snapshots/M1.json")
    t0 = Snapshot.load(recovered / "snapshots/T0.json")
    t1 = Snapshot.load(recovered / "snapshots/T-by-M1.json")
    t2 = Snapshot.load(refined / "snapshots/T2.json")
    reply0 = read(original / "task-repair-M0.raw.json")
    reply1 = read(recovered / "task-repair-M1.raw.json")
    assert reply0 == reply1
    assert read(recovered / "M0-recovered.json")["original_model_reply_sha256"] == digest((original / "task-repair-M0.raw.json").read_bytes())
    edits = [
        (recovered, "M1", m0, m1, loop.META_PATH,
         {"reason": read(recovered / "meta-self-edit-1.raw.json")["reason"], "edits": [{"old": loop.source_of(m0, loop.META_PATH), "new": read(recovered / "meta-self-edit-1.raw.json")["source"]}]}),
        (recovered, "T-by-M0", t0, Snapshot.load(recovered / "snapshots/T-by-M0.json"), loop.TASK_PATH, reply0),
        (recovered, "T-by-M1", t0, t1, loop.TASK_PATH, reply1),
        (refined, "T2", t1, t2, loop.TASK_PATH, read(refined / "task-refinement.raw.json")),
    ]
    for root, label, parent, child, path, reply in edits:
        before = loop.source_of(parent, path)
        after = apply_edits(before, reply)
        assert child.parent_id == parent.id
        assert after == loop.source_of(child, path) == (root / "versions" / label / path).read_text()
        with parent.check_out() as checkout:
            (checkout / path).write_text(after)
            assert parent.commit(checkout).id == child.id
        change = read(root / "versions" / label / "change.json")
        assert change["model_reason"] == reply["reason"] and change["source_sha256"] == digest(after.encode())
        diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile=parent.id+"/"+path, tofile=child.id+"/"+path))
        assert diff == (root / "versions" / label / "change.diff").read_text()
        recovery.corrected_validator(after, change["subject"], before)
        patches[label] = {"parent": parent.id, "child": child.id, "source_sha256": digest(after.encode())}

    # Match each saved parsed reply to the actual provider response.
    reply_files = [original / "task-repair-M0.raw.json", original / "self-edit-1.raw.json",
                   recovered / "meta-self-edit-1.raw.json", recovered / "task-repair-M1.raw.json",
                   refined / "task-refinement.raw.json"]
    for receipt, path in zip(receipts, reply_files, strict=True):
        assert decode(receipt["response"]["choices"][0]["message"]["content"]) == read(path)

    evidence = read(original / "meta-visible-learning.json")
    prior_rows = read(recovered / "evaluations/T-by-M1-learning.json")
    feedback1 = [{"meta_version": "M0", "patch": reply0,
                  "comparison": read(recovered / "M0-recovered.json")["comparison"],
                  "executed_results": read(recovered / "evaluations/T-by-M0-learning.json")}]
    feedback2 = {"actual_result": "Your revised Meta produced the exact same Task code as original Meta. No additional gain from self-edit.",
                 "continue_from": t1.id, "learning_results": prior_rows,
                 "instruction": "Inspect the remaining learning failures. Revise the current code with a reusable mechanism if possible. Do not repeat the already applied edit. Do not infer missing evidence from a name's position. Retain all successes."}
    activations = []
    for root, meta, task, ev, fb, request_index, label in [
        (original, m0, t0, evidence, [], 0, "M0"),
        (recovered, m1, t0, evidence, feedback1, 3, "M1"),
        (refined, m1, t1, read(refined / "meta-visible-learning.json"), feedback2, 4, "M1"),
    ]:
        messages = loop.execute_policy(loop.source_of(meta, loop.META_PATH), "task", loop.excerpts(loop.source_of(task, loop.TASK_PATH)), ev, fb)
        saved = read(root / ("executed-policy-" + label + ".json"))
        assert messages == read(requests[request_index])["messages"]
        assert saved["messages_sha256"] == digest(messages)
        assert saved["policy_sha256"] == digest(loop.source_of(meta, loop.META_PATH).encode())
        assert saved["meta_snapshot"] == meta.id
        activations.append(saved)

    comparison0 = loop.compare(read(recovered / "evaluations/T0-learning.json"), prior_rows)
    comparison2 = loop.compare(prior_rows, read(refined / "evaluations/T2-learning.json"))
    assert loop.acceptable(comparison0) and loop.acceptable(comparison2)
    assert not loop.acceptable(loop.compare(read(recovered / "evaluations/T-by-M0-learning.json"), prior_rows))
    assert not read(recovered / "selection.before-final.json")["meta_self_edit_promoted_on_learning"]
    assert read(refined / "selection.before-final.json")["task_selected_on_learning"] == t2.id
    totals = {key: sum((r["response"].get("usage") or {}).get(key, 0) for r in receipts)
              for key in ["prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens"]}
    assert len(receipts) == 5 and totals["total_tokens"] == 76858
    preserved = {}
    for folder in ["upstream-diagnosis-20261129", "conservative-repair-20261129", "evidence-selection-20261129"]:
        base = loop.ROOT / "results" / folder
        manifest = read(base / "MANIFEST.sha256.json")
        for name, sha in manifest.items():
            assert digest((base / name).read_bytes()) == sha, name
        preserved[folder] = len(manifest)
    demos = read(loop.ROOT / "docs/demo_archive/originals-1ad8a37.json")["files"]
    for name, sha in demos.items():
        assert digest((loop.ROOT / name).read_bytes()) == sha, name
    return {"status": "PASS", "audit_api_requests": 0, "audit_driver_sha256": digest(Path(__file__).read_bytes()),
            "replayed_evaluations": replayed, "breakdown": groups, "model_edits_reconstructed": patches,
            "actual_policy_activations_reconstructed": activations,
            "M0_M1_task_replies_identical": True, "withheld_case_marker_check": "PASS across all five requests; synthetic, not independent natural QA",
            "original_failed_attempt_preserved": True, "experiment_requests": len(receipts), "usage": totals,
            "provider_seconds": sum(r["seconds"] for r in receipts), "response_models": sorted({r["response"]["model"] for r in receipts}),
            "old_manifests_verified": preserved, "original_demo_files_verified": len(demos),
            "meta_strategy_gain_isolated": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    dump(args.output, result)
    print(json.dumps({"status": result["status"], "evaluations": len(result["replayed_evaluations"]), "api_requests": 0}))
