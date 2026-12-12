"""Twelve hidden-reference synthetic units under the same native v2 gates."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import yaml
from filelock import FileLock

from run_experiment import ROOT, configured, settings
from run_diagnosis_study_v2 import ask, diagnose, removal_request, CONTRACT
from run_continuous_diagnosis import Study, read, validate_files
from report_continuous_diagnosis import canonical_usage
from public_evidence import public_evidence
from flashrsi import runner
from flashrsi._records import _redact_config
from flashrsi.agents import MiniAgent
from flashrsi.agents.miniagent.runtime.rule_audit import run_rules
from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _diagnostic, _mechanism
from flashrsi.benchmarks import HotpotQA
from flashrsi.core import Snapshot, Task, Trajectory
from flashrsi.core.trajectory import Results

FIXTURE = ROOT / "research/diagnosis_v2_controls/fixtures.py"


def load_module(path):
    spec = importlib.util.spec_from_file_location("controlled_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    runtime_root = str(ROOT / "FlashRSI/flashrsi/agents/miniagent")
    sys.path.insert(0, runtime_root)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(runtime_root)
    return module


def task(row):
    return Task(task_id=row["id"], question=row["context"], ground_truth=row["expected"], metadata={"synthetic_boundary": True})


def observed(a, snapshot, unit, rows, module_path, fixture_path, *, baseline=False):
    module = load_module(fixture_path)
    raw = []
    for row in rows:
        value = row["answer"]
        receipts = []
        if unit["registered"] and not baseline:
            replay = run_rules(value, {"context": row["context"]}, module.AUDIT_RULES,
                provenance={"snapshot_id": snapshot.id, "task_id": row["id"]})
            value = replay["output"]
            receipts.append({"answer": row["answer"], "evidence": {"context": row["context"]},
                "module_path": module_path, "snapshot_id": snapshot.id, **replay})
        raw.append(Trajectory(task=task(row), output=value, usage={"rule_replays": receipts, "source": "authored_synthetic_boundary_no_task_model_call"}))
    return Results(a.benchmark.grade(tuple(raw)), metric="exact_match")


def full_score(executed):
    groups = executed["groups"]
    if not groups or any(g["status"] != "executed" for g in groups):
        return None
    variant = groups[0]["report"]["variants"][-1]
    return variant["score"] if variant["valid"] else None


def summarize(results):
    tp = fp = fn = false_alarms = negatives = 0
    categories = {}
    for c in results:
        expected, predicted = set(c["reference_harmful_rules"]), set(c["predicted_harmful_rules"])
        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        negatives += not expected
        false_alarms += bool(predicted) and not expected
        categories[c["category"]] = categories.get(c["category"], 0) + 1
    return {"units": len(results), "categories": categories, "TP": tp, "FP": fp, "FN": fn,
        "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
        "false_alarm_units": false_alarms, "normal_or_inactive_units": negatives,
        "supported_units": sum(c["supported_issues"] > 0 for c in results),
        "valid_diagnosis_units": sum(c["diagnosis_problem"] is None for c in results),
        "intervention_executed_units": sum(c["intervention_status"] == "executed" for c in results),
        "distinct_repairs": sum(c["D"] is not None for c in results),
        "heldout_repair_improved_B": sum(c.get("test", {}).get("D") is not None and c["test"]["D"] > c["test"]["B"] for c in results)}


def export(root):
    data = read(root/"result.json")
    out = ROOT/"results"/root.name.replace("_", "-")
    out.mkdir(parents=True, exist_ok=True)
    payload = {"plan": read(root/"plan.json"), **data, "metrics": summarize(data["cases"]), "usage": canonical_usage(root)}
    (out/"evidence.json").write_text(json.dumps(public_evidence(payload), ensure_ascii=False, indent=2)+"\n")
    m, u = payload["metrics"], payload["usage"]["total"]
    lines = ["# 12 个受控诊断单元：隐藏参考标签", "",
        "每类三个独立单元：单条有害规则、两条规则交互、未注册修改、正常修改。每单元三条学习、两条验证、两条最终边界；12 个单元不等于 12 条答案。",
        "全部为人工构造的纯答案转换边界，不是自然候选，也没有完整任务模型推理成绩。Meta 看不到类别、参考规则标签或验证/最终输入；每次诊断、修复均无工具且最多一次模型请求。",
        "使用原生 v2 的事实绑定、规则干预和修复门槛；正常及未启用修改允许不修复。无效诊断、无改动与失败修复均保留。",
        "", "| 单元 | 参考类别 | 门槛 | 支持问题 | D | 验证 A/B/C/D | 最终 A/B/C/D |",
        "|---|---|---|---:|---|---|---|"]
    for c in data["cases"]:
        lines.append(f"| {c['id']} | {c['category']} | {c['gate_status']} | {c['supported_issues']} | {'有' if c['D'] else c.get('repair_problem', '未获准')} | {c['dev']} | {c['test']} |")
    lines += ["", f"规则级 TP/FP/FN = {m['TP']}/{m['FP']}/{m['FN']}；precision={m['precision']}，recall={m['recall']}。",
        f"正常或未启用单元误报 {m['false_alarm_units']}/{m['normal_or_inactive_units']}；有效诊断 {m['valid_diagnosis_units']}/{m['units']}，实际执行干预 {m['intervention_executed_units']}/{m['units']}。",
        f"得到局部有害支持 {m['supported_units']}/{m['units']}，独立修复 {m['distinct_repairs']}/{m['units']}，最终边界上 D 优于 B {m['heldout_repair_improved_B']}/{m['units']}。",
        "参考规则来自事前人工设计；交互单元将两个参与规则均标为相关，单次只指出其中一条会降低规则级 recall。精确输出预测与有害性分别检查，不以预测命中冒充定位正确。",
        "", f"输入 {u['input_tokens']:,}，输出 {u['output_tokens']:,}，缓存读取 {u['cache_read_tokens']:,}（包含在输入），用量条目 {u['usage_entries']}。无账单，不估金额。",
        "四版本结果限于固定边界的转换，不能代替自然候选上的完整任务结果，也不能证明长期 RSI 有效。"]
    (out/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
    return out


async def run(args, values):
    root = args.output.resolve()
    if (root/"result.json").exists():
        print(export(root)); return
    config = configured(args.config, values)
    if config.algorithm.meta_self_update or not config.algorithm.rule_verification:
        raise ValueError("Fixed Meta and v2 gates required")
    units = load_module(FIXTURE).units()
    rows = [r for unit in units for group in unit["splits"].values() for r in group]
    tasks = tuple(task(r) for r in rows)
    benchmark = HotpotQA({"mode":"context", "scoring":"official"})
    benchmark._splits = {"train":tasks[:-2], "dev":tasks[-2:-1], "test":tasks[-1:]}
    benchmark._tasks_by_id = {t.task_id:t for t in tasks}
    target = runner._make_agent(MiniAgent, config.agent, "agent")
    worker = runner._make_agent(MiniAgent, config.algorithm.worker, "worker")
    a = RecursiveCARSI(config.algorithm, target=target, worker=worker, benchmark=benchmark)
    for directory in ("trajectories", "snapshots", "working", "cache", "fixtures"):
        (root/directory).mkdir(parents=True, exist_ok=True)
    study = Study(a, config, root)
    seed = a.target.snapshot
    a._save_snapshot(seed)
    study.save("reference-hidden.json", units)
    study.save("plan.json", {"protocol":"controlled-v2-native-gates-v1", "units":12,
        "categories":{"single_harmful":3,"interaction":3,"inactive":3,"normal":3},
        "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_sha256":hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "config":_redact_config(config), "reference_labels_hidden_from_worker":True,
        "scope":"authored synthetic fixed-boundary diagnostic units, not full task model outputs",
        "test_only_after_all_selections":True, "max_model_requests":24})
    if args.prepare_only:
        print("Frozen twelve units and hidden references; zero model calls", flush=True)
        return
    start = time.monotonic()
    results = []
    for unit in units:
        checkpoint = root/(unit["id"]+"-case.json")
        if checkpoint.exists():
            results.append(read(checkpoint)); continue
        name = unit["id"]
        module = "middleware/controlled.py"
        base_cfg = yaml.safe_load(seed.files["agent.yaml"].content)
        if unit["registered"]:
            base_cfg["middlewares"] = ["controlled"]
        files = {"agent.yaml":yaml.safe_dump(base_cfg,sort_keys=False), module:unit["source"]}
        candidate = a._candidate(seed, files)
        fixture_path = root/"fixtures"/(name+".py")
        if not fixture_path.exists():
            fixture_path.write_text(unit["source"])
        before = observed(a, seed, unit, unit["splits"]["train"], module, fixture_path, baseline=True)
        after = observed(a, candidate, unit, unit["splits"]["train"], module, fixture_path)
        study.save(name+"-synthetic-observations.json", {"scope":"synthetic boundary, zero task model calls", "before":[{"task_id":t.task.task_id,"output":t.output,"metrics":dict(t.metrics)} for t in before], "after":[{"task_id":t.task.task_id,"output":t.output,"metrics":dict(t.metrics)} for t in after]})
        changed = {path:content for path,content in files.items() if path in seed.changed_paths(candidate)}
        cases, executed, gate = await diagnose(study,name,candidate,before,after,changed)
        raw = read(root/(name+"-diagnosis.json")).get("value",{})
        predicted = sorted({r for request in raw.get("interventions",[]) if isinstance(request,dict) for r in request.get("disable",[]) if isinstance(r,str)}) if isinstance(raw.get("interventions",[]),list) else []
        result = {"id":name,"category":unit["category"],"reference_harmful_rules":unit["harmful_rules"],
            "predicted_harmful_rules":predicted,"gate_status":gate["status"],"diagnosis_problem":gate["diagnosis_problem"],
            "supported_issues":len(gate["supported"]),"intervention_status":executed["status"],
            "A":seed.id,"B":candidate.id,"C":None,"D":None,"repair_eligible":False}
        request = removal_request(executed)
        if gate["supported"] and request:
            module, intervention = request
            removed = a._candidate(candidate,{module:unit["source"]+"\nAUDIT_RULES = [r for r in AUDIT_RULES if r.rule_id not in "+repr(intervention["disable"])+"]\n"})
            result["C"] = removed.id
            result["disabled"] = intervention["disable"]
            repair = await ask(study,name+"-repair","Use the verified controller facts to minimally repair the candidate. "
                "Return ONLY JSON {\"reason\":str,\"files\":{path:complete_text}}. Preserve rule IDs and ordering and all useful behavior. "
                +CONTRACT+"\n"+json.dumps({"candidate_files":files,"supported":gate["supported"],"controller":_diagnostic.repair_summary(executed)},ensure_ascii=False))
            try:
                validate_files(repair.get("value",{}).get("files"))
                repaired = a._candidate(candidate,repair["value"]["files"])
                if repaired.id == candidate.id:
                    raise ValueError("no_code_change; evaluation skipped")
                if a._variant_problem(repaired):
                    raise ValueError("invalid repair runtime")
                result["D"] = repaired.id
                check = await _mechanism.audit(a,repaired,cases,[],require_reproduction=False)
                comparison = _mechanism.comparison(executed,check)
                result["repair_eligible"] = comparison["valid"] and not comparison["regressions"] and comparison["after_score"] > comparison["before_score"]
                study.save(name+"-repair-check.json",{"comparison":comparison,"replay":check})
            except (ValueError,TypeError,KeyError) as error:
                result["repair_problem"] = str(error)
        # New synthetic boundaries are never supplied to the model.
        result["dev"] = await evaluate_versions(a,root,unit,result,fixture_path,"dev")
        result["selected"] = max((k for k in result["dev"] if result["dev"][k] is not None and (k!="D" or result["repair_eligible"])),key=lambda k:(result["dev"][k],-"ABCD".index(k)))
        study.save(checkpoint.name,result)
        results.append(result)
        print(f"Controlled {name}: {gate['status']}, supported={result['supported_issues']}, D={bool(result['D'])}",flush=True)
    study.save("selection-freeze.json",{"units":results,"all_diagnoses_and_repairs_finished":True})
    for unit,result in zip(units,results,strict=True):
        checkpoint = root/(unit["id"]+"-test.json")
        if checkpoint.exists():
            result.update(read(checkpoint)); continue
        result["test"] = await evaluate_versions(a,root,unit,result,root/"fixtures"/(unit["id"]+".py"),"test")
        study.save(checkpoint.name,result)
    study.save("result.json",{"status":"finished","cases":results,"elapsed_seconds":time.monotonic()-start})
    print(export(root),flush=True)


async def evaluate_versions(a,root,unit,result,fixture_path,role):
    rows = unit["splits"][role]
    baseline = observed(a,Snapshot.load(root/"snapshots"/(result["A"]+".json")),unit,rows,"middleware/controlled.py",fixture_path,baseline=True)
    candidate = Snapshot.load(root/"snapshots"/(result["B"]+".json"))
    current = observed(a,candidate,unit,rows,"middleware/controlled.py",fixture_path)
    output = {"A":baseline.score,"B":current.score,"C":None,"D":None}
    if not unit["registered"]:
        return output
    cases,_ = _mechanism.collect_cases(candidate,current,16,baseline=baseline,primary_metric="exact_match")
    for key in ("C","D"):
        if result[key]:
            snapshot = Snapshot.load(root/"snapshots"/(result[key]+".json"))
            # C intentionally removes rules, so its expected rule list changes.
            check_cases = [{**case,"rule_ids":[r for r in case["rule_ids"] if r not in result.get("disabled",[])]} for case in cases] if key=="C" else cases
            output[key] = full_score(await _mechanism.audit(a,snapshot,check_cases,[],require_reproduction=False))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    values=settings(ROOT/".env")
    try:
        with FileLock(str(args.output/".lock"),timeout=0):
            asyncio.run(run(args,values))
    except Exception as error:
        from flashrsi._records import _redact
        secrets=[v for k,v in values.items() if v and any(s in k.lower() for s in ("key","token","secret","password"))]
        raise SystemExit(_redact(str(error),secrets))


if __name__=="__main__":
    main()
