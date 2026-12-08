"""Step 2: zero-API historical gate replay and GPU batch equivalence benchmark."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from .aggregators import build_paired_deltas, evaluate_gate_ablation
from .meta_agent import write_json
from .schemas import RolloutRecord, TaskExample


def gate_replay(output):
    source = Path(output) / "smoke_rollouts.json"
    data = json.loads(source.read_text())
    parent = [RolloutRecord(**r) for r in data["P0_base"]]
    results = {}
    for policy, rows in data.items():
        if policy == "P0_base":
            continue
        ds = build_paired_deltas(parent, [RolloutRecord(**r) for r in rows])
        results[policy] = {str(k): evaluate_gate_ablation(ds, k) for k in (4, 6, 8)}
    import hashlib
    report = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "api_calls": 0, "gpu_calls": 0, "policies": results}
    write_json(Path(output) / "gate_v2_replay.json", report)
    return report


def gpu_batch(output, tasks_path):
    import torch
    from .local_logits_runner import LocalLogitsTaskRunner
    from .run_qwen_rsi_study import BASE_PROMPT
    tasks = [TaskExample(**r) for r in json.loads(Path(tasks_path).read_text())][:12]
    if len(tasks) != 12:
        raise ValueError("Exactly first 12 saved smoke tasks required")
    runner = LocalLogitsTaskRunner()
    # Exclude one identical short warm-up per shape from timings; no compilation.
    runner.run_batch(tasks[:4], BASE_PROMPT, "warmup", max_new_tokens=8, batch_size=1)
    runner.run_batch(tasks[:4], BASE_PROMPT, "warmup", max_new_tokens=8, batch_size=4)
    runs = {}
    records = {}
    for size in (1, 4):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rows = runner.run_batch(tasks, BASE_PROMPT, "batch_validation", batch_size=size,
                                keep_token_entropies=True, max_new_tokens=256)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        records[size] = rows
        runs[str(size)] = {"elapsed_sec": elapsed, "questions_per_sec": len(tasks) / elapsed,
                           "generated_tokens": sum(r.num_tokens for r in rows),
                           "tokens_per_sec": sum(r.num_tokens for r in rows) / elapsed,
                           "rollouts": [r.to_dict() for r in rows]}
        print(f"batch_size={size} elapsed={elapsed:.3f}s", flush=True)
    pairs = [{"task_id": a.task_id, "same_normalized_answer": a.extracted_answer == b.extracted_answer,
              "answer_span_entropy_abs_diff": abs(a.answer_span_entropy - b.answer_span_entropy),
              "same_generated_text": a.raw_output == b.raw_output} for a, b in zip(records[1], records[4])]
    agreement = sum(p["same_normalized_answer"] for p in pairs) / len(pairs)
    mae = sum(p["answer_span_entropy_abs_diff"] for p in pairs) / len(pairs)
    speedup = runs["1"]["elapsed_sec"] / runs["4"]["elapsed_sec"]
    result = {"model": runner.model_id, "model_path": runner.model_path,
              "dtype": str(runner.model.dtype), "torch_version": torch.__version__,
              "device": torch.cuda.get_device_name(), "stop_token_ids": runner.stop_token_ids,
              "padding_side": runner.tokenizer.padding_side, "padding_width_mode": "call_global",
              "attention_backend": "sdpa", "fp16_reduced_precision_reduction": False, "max_new_tokens": 256,
              "num_tasks": len(tasks), "api_calls": 0, "normalized_answer_agreement": agreement,
              "answer_span_entropy_mae": mae, "throughput_speedup": speedup,
              "accuracy_passed": agreement >= .9 and mae < .005,
              "expected_speedup_2_5x_met": speedup >= 2.5,
              "timing_scope": "wall clock incl tokenization, generation, entropy, scoring; excludes model load and warmups",
              "runs": runs, "pairs": pairs}
    write_json(Path(output) / "batch_equivalence.json", result)
    if not result["accuracy_passed"]:
        raise RuntimeError("Batch equivalence acceptance failed; report preserved")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/verifiable-rsi-v2-smoke")
    p.add_argument("--tasks")
    p.add_argument("--gate-only", action="store_true")
    args = p.parse_args()
    gate_replay(args.output)
    if not args.gate_only:
        gpu_batch(args.output, args.tasks)
