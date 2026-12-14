"""Qwen counterpart to run_llama3_replication.py at a2304b4. Offline only."""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_llama3_replication as ref

PRIVATE = Path(os.environ.get("QWEN_INPUT", "~/private-qwen-v22")).expanduser()
OUT = PRIVATE / "matched-run"
MODEL = Path(os.environ.get("QWEN_MODEL", "/data/models/Qwen2.5-7B-Instruct"))
FULL = "Full_RiskComposite_beta0.25"


def read(path):
    return json.loads(path.read_text())


def main():
    os.umask(0o077)
    start = time.monotonic()
    ref.ROOT = PRIVATE  # Read sanitized candidate prompts only.
    ref.OUT_DIR = OUT
    ref.MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
    ref.MODEL_REV = "source_manifest_sha256:" + ref.hashlib.sha256(
        (MODEL / "source_manifest.json").read_bytes()).hexdigest()
    tasks = read(PRIVATE / "tasks.json")
    pool = read(PRIVATE / "DATA_MANIFEST.json")["pool_id_sha256"]["B0"]
    assert pool == ref.EXPECTED_POOL_SHA
    assert ref.canonical_hash(tasks) == "3e3e5bd5cd95e7056cd22416af7e19a723f9223de87a698688310bee04c1e32a"
    dev = [ref.TaskExample(**t) for t in tasks["dev_task"]]
    assert all(not t["gold_answer"] for t in tasks["final"])
    policies, seeds = ref.load_qwen_candidate_pool()
    ordered = [[s, v["policy_id"], v["policy_sha"]] for s, vals in seeds.items() for v in vals]
    if len(policies) != 16 or ref.canonical_hash(ordered) != "fa1ff3984562c37ebdceaaff660c98d2daed4590a15f7e8d7d0a54e8d8d9156a":
        raise ValueError("Candidate order or source differs from Llama3 A6")
    initial = next(k for k, p in policies.items() if p["policy_id"] == "seed_task")
    config = dict(pool_id_sha256=pool, model_repo=ref.MODEL_REPO, model_revision=ref.MODEL_REV,
                  candidates=seeds, baseline=initial, torch=ref.torch.__version__)
    if (OUT / "config.json").exists() and read(OUT / "config.json") != config:
        raise ValueError("Run configuration changed. Use a new output directory.")
    ref.write_json(OUT / "config.json", config)
    ref.update_status("load", f"{len(policies)} policies, {len(dev)} dev tasks")
    device = ref.pick_best_cuda_device()
    runner = ref.LocalLogitsTaskRunner(str(MODEL), device=device, dtype=ref.torch.float16)
    runner.model_id = "qwen2.5-7b"
    bs = ref.run_batch_preflight(runner, dev)

    if bs != 4:
        raise RuntimeError("Batch 4 equivalence failed. Matched run paused.")

    def evaluate(stage, items, keys):
        result = {}
        for i, key in enumerate(keys):
            p = policies[key]
            path = OUT / "checkpoints" / stage / (key + ".json")
            ref.update_status(stage, p["policy_id"], i, len(keys))
            if path.exists():
                rows = [ref.RolloutRecord(**r) for r in read(path)]
            else:
                rows = ref.evaluate_policy_by_domain(runner, items, p["policy_id"],
                                                     p["system_prompt"], p["post_rules_code"], bs)
                assert [r.task_id for r in rows] == [t.task_id for t in items]
                ref.write_json(path, [r.to_dict() for r in rows])
            assert [r.task_id for r in rows] == [t.task_id for t in items]
            result[key] = rows
            ref.update_status(stage, p["policy_id"], i + 1, len(keys))
        return result

    scores = evaluate("dev", dev, policies)
    sel, a2, a6 = ref.select_by_rmax_on_dev(initial, scores, seeds)
    frozen = OUT / "selection_by_rmax.before-final.json"
    if frozen.exists() and read(frozen) != sel:
        raise ValueError("Frozen selections changed")
    ref.write_json(frozen, sel)
    ref.write_json(OUT / "A2_gate_summary.json", a2)
    ref.write_json(OUT / "A6_acceptance.json", a6)
    groups = list(sel["unconstrained"].values())
    groups.extend(g for methods in sel["by_rmax"].values() for g in methods.values())
    keys = list(dict.fromkeys(x["policy_sha"] for g in groups for x in g.values()))
    gold = read(PRIVATE / "final_gold_sealed.json")
    assert ref.canonical_hash(gold) == "1a0a01aa99f69465275fdf835df2cd0a78d0fcb6655f5737c465a810475d46b9"
    final = [replace(ref.TaskExample(**t), gold_answer=gold[t["task_id"]]) for t in tasks["final"]]
    results = evaluate("final", final, keys)
    cache = {}

    def summarize(group):
        ids = tuple(group[s]["policy_sha"] for s in sorted(group))
        if ids not in cache:
            cache[ids] = ref.summarize_final_group(results[initial],
                {s: results[v["policy_sha"]] for s, v in group.items()})
        return dict(cache[ids], updates=sum(k != initial for k in ids))

    main_table = {m: summarize(g) for m, g in sel["unconstrained"].items()}
    grid = {r: {m: summarize(g) for m, g in methods.items()}
            for r, methods in sel["by_rmax"].items()}
    ref.write_json(OUT / "summary.json", dict(model_repo=ref.MODEL_REPO, pool_id_sha256=pool,
        batch_size=bs, unconstrained_main=main_table, pareto_by_rmax=grid,
        num_unique_dev_policies=len(policies), num_unique_final_policies=len(keys),
        last_invocation_seconds=time.monotonic()-start))
    lines = ["|方法|Macro EM ↑|退步题数 ↓|熵未升高的退步题数 ↓|更新次数|",
             "|---|---:|---:|---:|---:|"]
    for name, row in zip(["初始模型", "Mean-Score", "Mean-Entropy", "Ours"],
                         [main_table["B0"], main_table["B1_unconstrained"],
                          main_table["B2_unconstrained"], grid["2"][FULL]]):
        lines.append(f"|{name}|{row['macro_em_mean']:.2%}|{row['regressions_mean']:.2f}|"
                     f"{row['nonincreasing_entropy_regressions_mean']:.2f}|{row['updates']}/3|")
    (OUT / "table.md").write_text("\n".join(lines)+"\n")
    ref.write_json(OUT / "COMPLETED.json", {"completed_unix": time.time()})
    ref.update_status("done", "summary.json and table.md saved", 1, 1)


if __name__ == "__main__":
    main()
