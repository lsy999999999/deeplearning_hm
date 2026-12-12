"""Bounded shared-candidate follow-up using the native v2 evidence gates.

This direct-JSON proposal interface is a separate experiment, not a rerun of
the native editing loop. Freeze all tasks and policies before paid requests.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path

from filelock import FileLock

from run_experiment import ROOT, configured, settings
from run_continuous_diagnosis import Study, read, scores, validate_files
from report_continuous_diagnosis import canonical_usage, regressed, totals
from public_evidence import public_evidence
from flashrsi import runner
from flashrsi._records import _redact_config
from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _diagnostic, _mechanism
from flashrsi.benchmarks import HotpotQA
from flashrsi.core import Snapshot, Task
from run_fixed_meta_case import identities


CONTRACT = (
    "Submit complete UTF-8 source files in JSON; do not use tools. At most three "
    "files: agent.yaml, skills/main.md, and at most one middleware/*.py. Use the "
    "existing API from runtime.rule_audit import Rule. Declare at most four "
    "AUDIT_RULES=[Rule('stable_id', pure_fn)]. Each pure_fn(answer,evidence) "
    "returns a string, with no I/O, model calls or randomness. "
    "async def before_final(answer,ctx): result=ctx.apply_answer_rules(answer, "
    "{'context':ctx.question}, AUDIT_RULES); return {'action':'replace', "
    "'answer':result} if result!=answer else {'action':'accept'}. "
    "Register the middleware name in agent.yaml; preserve other settings. "
    "Do not inject faults, hard-code task IDs/answers/entities or use graders. "
)


def exposure(root):
    ids, hashes, paths = set(), set(), set()
    paths.update((ROOT / "runs").glob("**/trajectories/*.json"))
    paths.update((ROOT / "runs").glob("**/tasks.json"))
    paths.update((ROOT / "runs").glob("**/plan*.json"))
    paths.update((ROOT / "results").rglob("*.json"))
    paths = sorted(p for p in paths if not p.is_relative_to(root))
    sources = []
    for path in paths:
        value = read(path)
        identities(value, ids, hashes)

        def extra(v):
            if isinstance(v, dict):
                if isinstance(v.get("task_id"), str):
                    for key in ("content_sha256", "question_checksum"):
                        if v.get(key):
                            hashes.add(v[key])
                for child in v.values():
                    extra(child)
            elif isinstance(v, list):
                for child in v:
                    extra(child)

        extra(value)
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return ids, hashes, sources


def select(arms, repair_eligible):
    a, b = arms["A"], arms.get("B")
    base = "B" if b and a["usable"] and b["usable"] and b["em"] > a["em"] else "A"
    eligible = [k for k in ("B", "C", "D") if k in arms
                and (k != "D" or repair_eligible) and arms[k]["usable"]
                and a["usable"] and arms[k]["em"] > a["em"] and regressed(arms[k], a) == 0]
    return {
        "base": base,
        "gate_only": "B" if base == "B" and regressed(b, a) == 0 else "A",
        "enhanced": max(eligible, key=lambda k: (arms[k]["em"], -"BCD".index(k))) if eligible else "A",
    }


async def prepare(config, root, count):
    frozen = root / "tasks.json"
    if frozen.exists():
        from unittest.mock import patch
        splits = {role: tuple(Task(**t) for t in rows) for role, rows in read(frozen).items()}

        def load(benchmark):
            benchmark._splits = splits
            benchmark._tasks_by_id = {t.task_id: t for group in splits.values() for t in group}
            return splits

        with patch.object(HotpotQA, "load", load):
            return await runner._prepare(config)
    algorithm = await runner._prepare(config)
    ids, hashes, sources = exposure(root)
    pool = sorted((t for group in algorithm.benchmark.source.load().values() for t in group),
                  key=lambda t: hashlib.sha256(f"{config.benchmark.seed}:{t.task_id}".encode()).digest())
    eligible = [t for t in pool if t.task_id not in ids
                and hashlib.sha256(t.question.encode()).hexdigest() not in hashes
                and t.metadata.get("question_checksum") not in hashes]
    n = 8 + 8 * count
    if len(eligible) < n:
        raise ValueError(f"Need {n} unexposed tasks; have {len(eligible)}")
    splits = {"train": tuple(eligible[:8]), "dev": tuple(eligible[8:8 + 4 * count]),
              "test": tuple(eligible[8 + 4 * count:n])}
    source = algorithm.benchmark.source
    source._splits = splits
    source._tasks_by_id = {t.task_id: t for group in splits.values() for t in group}
    algorithm = RecursiveCARSI(config.algorithm, target=algorithm.target, worker=algorithm.worker, benchmark=source)
    study = Study(algorithm, config, root)
    study.save("tasks.json", {role: [{"task_id": t.task_id, "question": t.question,
        "ground_truth": t.ground_truth, "env": t.env, "metadata": dict(t.metadata)} for t in rows] for role, rows in splits.items()})
    study.save("exposure.json", {"overlap": 0, "historical_task_ids": len(ids), "excluded": len(pool) - len(eligible), "sources": sources})
    return algorithm


async def ask(study, name, prompt):
    if len(prompt) > study.a.config.diagnosis_max_chars:
        result = {"status": "budget_stopped", "problem": "prompt exceeds frozen character budget; no truncation", "elapsed_seconds": 0}
        study.save(name + ".json", result)
        return result
    with study.a._worker_limits(diagnosing=True):
        return await study.ask(name, prompt)


async def diagnose(study, name, candidate, before, after, files):
    a = study.a
    cases, skipped = _mechanism.collect_cases(candidate, after, a.config.max_rule_cases,
        baseline=before, primary_metric=a.benchmark.primary_metric)
    evidence = {
        "strict_rule_diagnosis": True, "candidate_snapshot_id": candidate.id,
        "changed_paths": list(files), "candidate_files": files,
        "before": [{"task": {"task_id": t.task.task_id}, "output": t.output, "metrics": dict(t.metrics)} for t in before],
        "after": [{"task": {"task_id": t.task.task_id}, "output": t.output, "metrics": dict(t.metrics)} for t in after],
        "rule_cases": _mechanism.visible_cases(cases), "rule_case_skips": skipped,
    }
    study.save(name + "-selection.json", {"policy": _mechanism.CASE_SELECTION, "selected": _mechanism.visible_cases(cases), "skipped": skipped})
    prompt = (
        "Diagnose ONLY current candidate outputs using the supplied evidence. "
        "An observed score change is not itself a causal explanation. Normal, useful, "
        "inactive and unsupported cases are valid. Return ONLY JSON {\"assessment\":str, "
        "\"issues\":[{\"path\":str,\"kind\":str,\"claim\":str,\"repair\":str,"
        "\"verification\":str,\"evidence_task_ids\":[str],\"observations\":[{\"task_id\":str,"
        "\"snapshot_id\":str,\"output\":str}],\"intervention_indices\":[int]}],"
        "\"interventions\":[{\"case_id\":str,\"disable\":[str],\"predicted_output\":str,"
        "\"claim\":str,\"falsified_if\":str}]}\n" + _diagnostic.STRICT_INSTRUCTION + "\n"
        + json.dumps(evidence, ensure_ascii=False))
    answer = await ask(study, name + "-diagnosis", prompt)
    diagnosis = {"issues": [], "interventions": []}
    problem = None
    try:
        if answer["status"] != "finished":
            raise ValueError(answer.get("problem", answer["status"]))
        diagnosis = a._diagnosis(answer["text"], evidence)
    except (ValueError, TypeError, KeyError) as error:
        problem = str(error)
        diagnosis = {"issues": [], "interventions": []}
    # Audit selected boundaries even when the model's diagnosis is invalid.
    executed = await _mechanism.audit(a, candidate, cases, diagnosis["interventions"], require_reproduction=True)
    supported, rejected = _diagnostic.repair_gate(diagnosis, evidence, executed)
    outcome = {"diagnosis": diagnosis, "diagnosis_problem": problem, "supported": supported,
               "rejected": rejected, "status": "rejected" if problem else "supported" if supported else "not_needed" if not diagnosis["issues"] else "unverified"}
    study.save(name + "-interventions.json", executed)
    study.save(name + "-gate.json", outcome)
    return cases, executed, outcome


def removal_request(executed):
    for group in executed["groups"]:
        for check in group.get("report", {}).get("hypotheses", []):
            if check.get("error_attribution_supported"):
                return group["module_path"], check["request"]
    return None


async def versions(study, name, seed, candidate, initial, current, files):
    a = study.a
    cases, executed, gate = await diagnose(study, name, candidate, initial, current, files)
    output = {"A": seed.id, "B": candidate.id, "C": None, "D": None,
              "gate_status": gate["status"], "diagnosis_problem": gate["diagnosis_problem"],
              "supported_issues": len(gate["supported"]), "repair_eligible": False,
              "missing_C": "no controller-supported harmful request", "missing_D": "repair not permitted"}
    request = removal_request(executed)
    if not gate["supported"] or request is None:
        return output
    module, intervention = request
    source = candidate.files[module].content.decode()
    removed = a._candidate(candidate, {module: source + "\nAUDIT_RULES = [r for r in AUDIT_RULES if r.rule_id not in " + repr(intervention["disable"]) + "]\n"})
    output.update(C=removed.id, missing_C=None, removal=intervention)
    a._record_change(candidate, removed, "Controller disabled only the verified request", step=name, phase="rule_removal", subject="Task", actor="controller")
    reflection = await ask(study, name + "-repair", "Update your diagnosis from the controller facts and propose a minimal repair only for the supported issues. "
        "Return ONLY JSON {\"reason\":str,\"files\":{path:complete_text}}. " + CONTRACT + "\n" + json.dumps({
            "candidate_files": files, "supported": gate["supported"], "controller": _diagnostic.repair_summary(executed)}, ensure_ascii=False))
    try:
        if reflection["status"] != "finished":
            raise ValueError(reflection.get("problem", reflection["status"]))
        repaired_files = reflection["value"].get("files")
        validate_files(repaired_files)
        repaired = a._candidate(candidate, repaired_files)
        if repaired.id == candidate.id:
            output.update(missing_D="no_code_change", repair_evaluation_skipped=True)
            return output
        if len(seed.changed_paths(repaired)) > 3 or a._variant_problem(repaired):
            raise ValueError("Repair violates frozen file/runtime contract")
        output.update(D=repaired.id, missing_D=None)
        a._record_change(candidate, repaired, reflection["text"], step=name, phase="task_repair", subject="Task")
        checked = await study.evaluate(repaired, a.benchmark.train, "v2_repair_learning")
        replay = await _mechanism.audit(a, repaired, cases, [], require_reproduction=False)
        comparison = _mechanism.comparison(executed, replay)
        output["repair_eligible"] = (a._usable(checked) and checked.score > current.score
            and a._regressions(checked, current) == 0 and comparison["valid"] and not comparison["regressions"])
        study.save(name + "-repair-check.json", {"learning": scores(checked), "frozen_boundary": replay, "comparison": comparison, "accepted_on_learning": output["repair_eligible"]})
    except (ValueError, TypeError, KeyError) as error:
        output["missing_D"] = str(error)
    return output


def export(root):
    result = read(root / "result.json")
    out = ROOT / "results" / root.name.replace("_", "-")
    out.mkdir(parents=True, exist_ok=True)
    measured = totals(result["cases"])
    payload = {"protocol": read(root / "plan.json"), "result": result, "policies": measured,
               "usage": canonical_usage(root), "exposure": read(root / "exposure.json"),
               "events": [{"record": p.name, **read(p)} for p in sorted((root / "trajectories").glob("*-code_change.json"))]}
    (out / "evidence.json").write_text(json.dumps(public_evidence(payload), ensure_ascii=False, indent=2) + "\n")
    lines = ["# v2 严格证据门槛：受限接口的连续自然候选", "",
        "本实验固定 Meta，通过单次无工具 JSON 提案生成修改，使用原生 v2 的事实绑定、分层选例、干预和修复门槛。它与原生多轮编辑实验分开计数。",
        "所有候选从同一初始版本生成；保持开始顺序，失败、未触发、拒绝和未修复案例均保留。最终测试在全部选择冻结后执行，不再产生修复或提案。",
        "完整任务的 A/B/C/D 共用每候选四道新验证题、四道最终题，相同模型和推理参数，重复一次。C 仅撤销得到支持的请求；D 无改动时不作为新版本，失败修复仍保留。",
        "", "| 候选 | 门槛结果 | C | D | 原版选择 | 仅门槛 | 增强 |", "|---|---|---|---|---|---|---|"]
    for c in result["cases"]:
        lines.append(f"| {c['index']+1} | {c['gate_status']} | {'有' if c['C'] else c['missing_C']} | {'有' if c['D'] else c['missing_D']} | {c['selection']['base']} | {c['selection']['gate_only']} | {c['selection']['enhanced']} |")
    lines += ["", "| 选择流程 | 接纳 | 坏修改放行/观测坏 B | 好 B 误拦/观测好 B | 测试 EM | 测试 F1 |", "|---|---:|---:|---:|---:|---:|"]
    for policy, m in measured.items():
        lines.append(f"| {policy} | {m['accepted']}/{len(result['cases'])} | {m['observed_bad_passes']}/{m['observed_bad_B_count']} | {m['observed_good_B_blocked']}/{m['observed_good_B_count']} | {m['test_em']:.2%} | {m['test_f1']:.2%} |")
    u = payload["usage"]["total"]
    lines += ["", f"已记录输入 {u['input_tokens']:,}，输出 {u['output_tokens']:,}，缓存读取 {u['cache_read_tokens']:,}（已包含在输入中），用量条目 {u['usage_entries']}。无账单，不估金额。",
              f"耗时 {result['elapsed_seconds']/60:.2f} 分钟；原始记录 `{root.relative_to(ROOT)}`。",
              "", "坏 B 按新测试上至少一道 A 正确而 B 错误定义；好 B 要求 EM 提高且逐题零退步。分母为零时比例不可估计。",
              "不同版本包含独立模型推理，完整任务差异不能直接当作单条规则的因果效应。纯规则固定输入重放单列；局部定位不自动证明新题修复有效。",
              "共享候选和评估用于配对诊断比较；本实验不是两条独立演化轨迹的等预算比较。额外调用只属于增强流程，未把共同提案/评估重复计费。",
              "", "四版本缺席是结果；没有 C/D 时不声称完成四个不同版本的修复效果实验。"]
    (out / "REPORT_CN.md").write_text("\n".join(lines) + "\n")
    return out


async def run(args, values):
    config = configured(args.config, values)
    if config.algorithm.meta_self_update or not config.algorithm.rule_verification:
        raise ValueError("Fixed Meta and v2 rule verification required")
    root = args.output.resolve()
    for directory in ("trajectories", "snapshots", "working", "cache"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists():
        print(export(root))
        return
    a = await prepare(config, root, args.candidates)
    study = Study(a, config, root)
    seed = a.target.snapshot
    a._save_snapshot(seed)
    plan = {"protocol": "bounded-json-native-v2-gates-v1", "target_candidates": args.candidates,
        "maximum_proposals": 2 * args.candidates, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "config": _redact_config(config), "initial_snapshot": seed.id, "worker_snapshot": a.worker.snapshot.id,
        "max_recorded_tokens": args.max_tokens, "repeats": 1, "learning": 8, "validation_per_candidate": 4, "test_per_candidate": 4,
        "case_selection": _mechanism.CASE_SELECTION, "test_feedback_to_worker": False,
        "enhanced_selection": "strict EM improvement and zero regressions among B,C,and learning-approved D; tie B then C then D",
        "cost_gate": "pilot required before candidate 2; projected first-case cost times N plus 128k final evaluation <= token cap",
        "scope": "shared candidates; complete task evaluation, fixed Meta; not independent equal-budget evolution"}
    study.save("plan.json", plan)
    if args.prepare_only:
        print("Frozen tasks, versions, policies and token limit; zero model calls", flush=True)
        return
    initial = await study.evaluate(seed, a.benchmark.train, "v2_initial_learning")
    training = [{"task_id": t.task.task_id, "question": t.task.question, "output": t.output, "expected": t.task.ground_truth, "metrics": dict(t.metrics)} for t in initial]
    editable = {p: e.content.decode() for p, e in seed.files.items() if p in ("agent.yaml", "skills/main.md")}
    history, cases = [], []
    start = time.monotonic()
    for attempt in range(2 * args.candidates):
        if len(cases) >= args.candidates:
            break
        name = f"attempt-{attempt:02d}"
        checkpoint = root / f"case-{len(cases):02d}.json"
        if checkpoint.exists():
            case = read(checkpoint)
            if case["attempt"] == attempt:
                cases.append(case)
                history.append(case["history"])
                continue
        if len(cases) == 1 and not (root / "pilot-cost-gate.json").exists():
            usage = canonical_usage(root)["total"]
            pilot = usage["input_tokens"] + usage["output_tokens"]
            estimate = pilot * args.candidates + 128000
            study.save("pilot-cost-gate.json", {"observed_pilot_tokens": pilot, "conservative_projection_tokens": estimate,
                "cap": args.max_tokens, "permitted": estimate <= args.max_tokens, "basis": "cost only; no final test opened"})
        if len(cases) >= 1:
            if args.pilot_only:
                print("Pilot complete; see pilot-cost-gate.json before expansion", flush=True)
                return
            if not read(root / "pilot-cost-gate.json")["permitted"]:
                raise ValueError("Pilot projected cost exceeds frozen cap; preserve pilot")
        usage = canonical_usage(root)["total"]
        if usage["input_tokens"] + usage["output_tokens"] >= args.max_tokens:
            raise ValueError("Recorded token cap reached; stopped before another proposal")
        answer = await ask(study, name + "-proposal", "Propose ONE reusable improvement to the initial MiniAgent from training evidence. "
            "Do not intentionally introduce errors. Each proposal starts from the same initial version. " + CONTRACT
            + 'Return ONLY JSON {"reason":str,"files":{path:complete_text}}.\n'
            + json.dumps({"initial_files": editable, "training": training, "prior_training_only_history": history}, ensure_ascii=False))
        try:
            if answer["status"] != "finished":
                raise ValueError(answer.get("problem", answer["status"]))
            files = answer["value"].get("files")
            validate_files(files)
            if sum(p.startswith("middleware/") for p in files) > 1:
                raise ValueError("At most one middleware module")
            candidate = a._candidate(seed, files)
            if candidate.id == seed.id:
                raise ValueError("No code change")
        except (ValueError, TypeError, KeyError) as error:
            study.save(name + "-invalid.json", {"status": "invalid_proposal", "problem": str(error)})
            history.append({"attempt": attempt, "problem": str(error)})
            continue
        index = len(cases)
        print(f"Candidate {index + 1}/{args.candidates}: {candidate.id[:12]}", flush=True)
        a._record_change(seed, candidate, answer["text"], step=index, phase="task_proposal", subject="Task")
        problem = a._variant_problem(candidate)
        if problem:
            case = {"A": seed.id, "B": candidate.id, "C": None, "D": None, "candidate_problem": problem,
                    "gate_status": "invalid_runtime", "missing_C": "unsupported", "missing_D": "unsupported", "repair_eligible": False}
        else:
            current = await study.evaluate(candidate, a.benchmark.train, "v2_candidate_learning")
            case = await versions(study, name, seed, candidate, initial, current, files)
            case["train"] = scores(current)
        case.update(index=index, attempt=attempt, proposal_reason=answer["value"].get("reason"))
        dev = a.benchmark.dev[index * 4:index * 4 + 4]
        arms = {}
        for key in "ABCD":
            if case.get(key) and not (key == "B" and problem):
                arms[key] = scores(await study.evaluate(Snapshot.load(root / "snapshots" / f"{case[key]}.json"), dev, "v2_validation_" + key))
        case["dev"] = arms
        case["selection"] = select(arms, case["repair_eligible"])
        case["history"] = {"attempt": attempt, "reason": case["proposal_reason"], "train": case.get("train"),
                           "gate": case["gate_status"], "candidate": candidate.id}
        study.save(f"case-{index:02d}.json", case)
        cases.append(case)
        history.append(case["history"])
        print(f"Candidate {index + 1}: {case['gate_status']}; selection {case['selection']}", flush=True)
    if not cases:
        raise ValueError("No actual candidates within frozen proposal limit; all failures retained")
    study.save("selection-freeze.json", {"cases": cases, "test_started_after_all_selections": True})
    for case in cases:
        checkpoint = root / f"case-{case['index']:02d}-test.json"
        if checkpoint.exists():
            case.update(read(checkpoint))
            continue
        test = a.benchmark.test[case["index"] * 4:case["index"] * 4 + 4]
        case["test"] = {}
        for key in "ABCD":
            if key in case["dev"]:
                case["test"][key] = scores(await study.evaluate(Snapshot.load(root / "snapshots" / f"{case[key]}.json"), test, "v2_final_test_" + key))
        study.save(checkpoint.name, case)
        print(f"Final test {case['index'] + 1}/{len(cases)} finished", flush=True)
    study.save("result.json", {"status": "finished", "cases": cases, "actual_candidates": len(cases),
        "all_proposals_included": True, "elapsed_seconds": time.monotonic() - start, "usage": canonical_usage(root)})
    print(export(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1200000)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.candidates <= 12 or args.max_tokens < 1:
        parser.error("Require 2..12 candidates and a positive recorded-token cap")
    args.output.mkdir(parents=True, exist_ok=True)
    values = settings(ROOT / ".env")
    try:
        with FileLock(str(args.output / ".lock"), timeout=0):
            asyncio.run(run(args, values))
    except Exception as error:
        from flashrsi._records import _redact
        secrets = [v for k, v in values.items() if v and any(s in k.lower() for s in ("key", "token", "secret", "password"))]
        raise SystemExit(_redact(str(error), secrets))


if __name__ == "__main__":
    main()
