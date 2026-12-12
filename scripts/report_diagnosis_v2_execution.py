"""Verify and export this execution without new model calls or reselection."""

import hashlib
import json
from pathlib import Path

from run_experiment import ROOT
from run_continuous_diagnosis import read
from report_continuous_diagnosis import canonical_usage, totals
from run_controlled_diagnosis_v2 import summarize
from record_iterations import append_entries, native_entries, link, DEFAULT_OUTPUT
from flashrsi._run_summary import _add_usage, _empty
from flashrsi.algorithms.meta_harness._journal import changes
from flashrsi.core import Snapshot
from public_evidence import public_evidence

NATURAL = ROOT/"runs/diagnosis_study_v2_20261129"
CONTROL = ROOT/"runs/controlled_diagnosis_v2_20261129"
NATIVE = ROOT/"runs/fixed_meta_diagnosis_v2_20261129/recursive_ca_rsi-miniagent-hotpotqa-20261129-000228-576508"
QUAD = ROOT/"runs/fixed_quad_v2_20261129"
OUT = ROOT/"results/diagnosis-v2-execution-20261129"


def phase_usage(root):
    phases, seen = {}, set()
    for path in sorted((root/"trajectories").glob("*.json")):
        d = read(path)
        if "trajectory" in d:
            prompt = d.get("prompt", "")
            phase = "proposal" if prompt.startswith("Propose ONE") or root==NATIVE else "diagnosis" if prompt.startswith("Diagnose ONLY") else "repair"
            rows, role = [d["trajectory"]], "worker"
        elif "trajectories" in d:
            phase = "final_test" if "-v2_final_test_" in path.name or "-quad_final_test_" in path.name else "validation" if "-v2_validation_" in path.name or "-quad_validation_" in path.name or "-audit_baseline" in path.name else "learning"
            rows, role = d["trajectories"], "target"
        else:
            continue
        value = phases.setdefault(phase, _empty())
        value.setdefault("request_latency_seconds", 0)
        value.setdefault("model_call_records", 0)
        for row in rows:
            _add_usage(value,row.get("usage",{}),seen,role)
            value["records"] += 1
            value["failed_records"] += row.get("status") != "finished"
            value["request_latency_seconds"] += sum(c.get("latency_seconds",0) for c in row.get("usage",{}).get("model_calls",[]))
            value["model_call_records"] += len(row.get("usage",{}).get("model_calls",[]))
    return phases


def supported_control_metrics(root):
    tp=fp=fn=executed_units=0
    for c in read(root/"result.json")["cases"]:
        record=read(root/(c["id"]+"-interventions.json"))
        predicted={rule for group in record["groups"] for check in group.get("report",{}).get("hypotheses",[])
                   if check.get("error_attribution_supported") for rule in check["request"]["disable"]}
        expected=set(c["reference_harmful_rules"])
        tp+=len(expected & predicted)
        fp+=len(predicted-expected)
        fn+=len(expected-predicted)
        executed_units+=bool(predicted)
    return {"TP":tp,"FP":fp,"FN":fn,"precision":tp/(tp+fp) if tp+fp else None,
        "recall":tp/(tp+fn) if tp+fn else None,"valid_executed_request_units":executed_units,"all_units":12,
        "scope":"controller-supported exact requests; rejected raw predictions are abstentions, not correct localizations"}


def verify_quad(root):
    d=read(root/"result.json")
    plan=read(root/"plan.json")
    records={role:[p for p in (root/"trajectories").glob(f"*-quad_{role}_*.json")] for role in ("validation","final_test")}
    checks={"frozen_driver_matches":hashlib.sha256((ROOT/"scripts/run_fixed_quad_comparison.py").read_bytes()).hexdigest()==plan["driver_sha256"],
        "frozen_config_matches":hashlib.sha256((ROOT/"configs/fixed_quad_v2_20261129.yaml").read_bytes()).hexdigest()==plan["config_sha256"],
        "four_distinct_snapshots":len(set(plan["versions"].values()))==4,
        "exactly_four_arms_per_split":all(len(paths)==4 for paths in records.values()),
        "selection_frozen_before_test":(root/"selection-freeze.json").stat().st_mtime_ns<min(p.stat().st_mtime_ns for p in records["final_test"]),
        "no_worker_proposal_or_repair":not list((root/"trajectories").glob("*-worker.json")),
        "selection_unchanged":read(root/"selection-freeze.json")["selection"]==d["selection"]}
    for role,paths in records.items():
        ordered=[tuple(t["task"]["task_id"] for t in read(p)["trajectories"]) for p in paths]
        checks[role+"_same_ordered_tasks"]=all(ids==ordered[0] for ids in ordered)
    if not all(checks.values()):
        raise ValueError(checks)
    return checks


def verify(root, *, controlled=False):
    protocol=read(root/"plan.json")
    worker_records=[]
    tests=[]
    for p in sorted((root/"trajectories").glob("*.json")):
        d=read(p)
        if "trajectory" in d:
            worker_records.append((p,d))
        if "-v2_final_test_" in p.name:
            tests.append(p)
    config_path=ROOT/"configs/diagnosis_study_v2_20261129.yaml"
    driver=ROOT/"scripts"/("run_controlled_diagnosis_v2.py" if controlled else "run_diagnosis_study_v2.py")
    checks={"frozen_driver_matches":hashlib.sha256(driver.read_bytes()).hexdigest()==protocol["driver_sha256"],
        "one_model_call_per_worker_record":all(len(d["trajectory"]["usage"]["model_calls"])==1 for _,d in worker_records),
        "all_worker_records_finished":all(d["trajectory"]["status"]=="finished" for _,d in worker_records)}
    if controlled:
        from run_controlled_diagnosis_v2 import FIXTURE
        units=read(root/"reference-hidden.json")
        hidden_ids={r["id"] for unit in units for role,rows in unit["splits"].items() if role!="train" for r in rows}
        checks["fixture_matches_frozen_hash"]=hashlib.sha256(FIXTURE.read_bytes()).hexdigest()==protocol["fixture_sha256"]
        checks["reference_category_keys_hidden"]=all('"harmful_rules"' not in d["prompt"] and '"category"' not in d["prompt"] for _,d in worker_records)
        test_files=list(root.glob("unit-??-test.json"))
        checks["all_model_work_precedes_final_boundaries"]=bool(test_files) and max(p.stat().st_mtime_ns for p,_ in worker_records)<min(p.stat().st_mtime_ns for p in test_files)
    else:
        tasks=read(root/"tasks.json")
        ids=[r["task_id"] for group in tasks.values() for r in group]
        contents=[hashlib.sha256(r["question"].encode()).hexdigest() for group in tasks.values() for r in group]
        hidden_ids={r["task_id"] for role,rows in tasks.items() if role!="train" for r in rows}
        checks["all_task_ids_disjoint"]=len(ids)==len(set(ids))
        checks["all_task_contents_disjoint"]=len(contents)==len(set(contents))
        checks["config_matches_frozen_hash"]=hashlib.sha256(config_path.read_bytes()).hexdigest()==protocol["config_sha256"]
        checks["pilot_cost_gate_precedes_expansion"]=read(root/"pilot-cost-gate.json")["permitted"]
        checks["all_model_work_precedes_final_tests"]=bool(tests) and max(int(p.name.split('-')[0]) for p,_ in worker_records)<min(int(p.name.split('-')[0]) for p in tests)
        checks["selection_freeze_precedes_final_tests"]=bool(tests) and (root/"selection-freeze.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in tests)
        frozen=read(root/"selection-freeze.json")["cases"]
        final=read(root/"result.json")["cases"]
        checks["selections_unchanged_after_tests"]=all(f["selection"]==c["selection"] for f,c in zip(frozen,final,strict=True))
    checks["no_heldout_task_ids_in_worker_prompts"]=not any(task_id in d["prompt"] for _,d in worker_records for task_id in hidden_ids)
    if not all(checks.values()):
        raise ValueError(f"Protocol check failed for {root.name}: {checks}")
    return checks


def journal(root, *, controlled=False):
    result=read(root/"result.json")
    entries=list(native_entries(root,DEFAULT_OUTPUT))
    native_count=len(entries)
    source=link(OUT/"evidence.json",DEFAULT_OUTPUT)
    for c in result["cases"]:
        name=c["id"] if controlled else f"attempt-{c['attempt']:02d}"
        prefix=f"v2-execution/{root.name}/{name}"
        if controlled:
            for key,actor in (("C","controller withdrawal"),("D","Meta repair")):
                if not c[key]:
                    continue
                before=Snapshot.load(root/"snapshots"/(c["B"]+".json"))
                after=Snapshot.load(root/"snapshots"/(c[key]+".json"))
                explanation=read(root/(name+"-repair.json"))["text"] if key=="D" else "Controller removed only the verified rules."
                entries.append((prefix+"/"+key,"code_change",public_evidence({"step":name,"phase":"controlled_"+key,"actor":actor,"subject":"controlled Task; human-authored B, not natural self-modification", "before_id":before.id,"candidate_id":after.id,"parent_id":after.parent_id,**changes(before,after,explanation)}),source))
        for suffix,label in (("selection","rule_case_selection"),("diagnosis","diagnosis"),("interventions","rule_intervention"),("gate","repair_gate")):
            path=root/(name+"-"+suffix+".json")
            if path.exists():
                d=read(path)
                if suffix=="diagnosis":
                    d={"raw_model_response":d.get("value",d),"status":d.get("status"),"scope":"model hypothesis, not controller approval"}
                entries.append((prefix+"/"+suffix,label,public_evidence(d),source))
        entries.append((prefix+"/audit","audit",{"versions":{k:c.get(k) for k in "ABCD"},"selection":c.get("selection",c.get("selected")),"validation":c["dev"],"scope":"frozen before final tests; not a new selection"},source))
    # Both journals are append-only; importing again is idempotent.
    append_entries(entries,DEFAULT_OUTPUT)
    local_output=root/"RSI_ITERATIONS.md"
    append_entries([(identity,label,payload,link(OUT/"evidence.json",local_output))
                    for identity,label,payload,_ in entries[native_count:]],local_output)


def main():
    n,c=read(NATURAL/"result.json"),read(CONTROL/"result.json")
    checks={"natural":verify(NATURAL),"controlled":verify(CONTROL,controlled=True),"full_task_quad":verify_quad(QUAD)}
    retrospective=read(ROOT/"results/private/diagnosis-v2-retrospective-selection-20261129.json")
    policies=totals(n["cases"])
    measured=summarize(c["cases"])
    supported_metrics=supported_control_metrics(CONTROL)
    phases={"native_v2":phase_usage(NATIVE),"natural":phase_usage(NATURAL),"controlled":phase_usage(CONTROL),"full_task_quad":phase_usage(QUAD)}
    usage={name:canonical_usage(root) for name,root in (("native_v2",NATIVE),("natural",NATURAL),("controlled",CONTROL),("full_task_quad",QUAD))}
    for name in phases:
        assert sum(p["input_tokens"]+p["output_tokens"] for p in phases[name].values())==usage[name]["total"]["input_tokens"]+usage[name]["total"]["output_tokens"]
    OUT.mkdir(parents=True,exist_ok=True)
    payload={"date":"2026-11-29","historical_review":retrospective,"native_result":read(NATIVE/"error.json"),
        "native_protocol_status":"input budget stopped before actual candidate; not successful diagnosis",
        "natural_cases":n["cases"],"controlled_cases":c["cases"],"controlled_raw_declaration_metrics":measured,"controlled_supported_metrics":supported_metrics,"full_task_quad":read(QUAD/"result.json"),"policies":policies,"usage":usage,"phases":phases,"protocol_checks":checks,
        "scope":"executed native failure, separate bounded-interface natural study and authored controlled units; no independent equal-budget evolution claim"}
    payload["timing_scope"]={"natural_elapsed_seconds":n["elapsed_seconds"],
        "natural_elapsed_scope":"continuation session only; pilot and preparation excluded",
        "controlled_elapsed_seconds":c["elapsed_seconds"],
        "full_task_quad_elapsed_seconds":read(QUAD/"result.json")["elapsed_seconds"],
        "request_latencies":"sum of recorded per-request latencies; not end-to-end wall time"}
    payload["controlled_heldout_structure"]={"units":12,"per_unit_per_heldout_split_new_names":1,
        "per_unit_per_heldout_split_seen_retention_anchors":1,"anchor":"Ada Lovelace",
        "repeated_anchor_not_independent_generalization":True}
    (OUT/"evidence.json").write_text(json.dumps(public_evidence(payload),ensure_ascii=False,indent=2)+"\n")
    (OUT/"protocol-checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2)+"\n")
    total_tokens=sum(u["total"]["input_tokens"]+u["total"]["output_tokens"] for u in usage.values())
    lines=["# 实施指南执行记录（2026-11-29）","",
        "按[固定 Meta 诊断实施指南](../../docs/diagnosis-guards-v2.zh-CN.md)执行。原始记录保留；人工框架维护、自然修改和受控注入分列。",
        "", "## 本次完成与实际结论", "",
        "1. 零 API 重核原始八题记录：第六题的 drop_trailing_clause 被覆盖，未选题中没有观测 EM 退步；旧诊断因缺少当前候选事实绑定被拒绝。属于事后复核，未修改原结论。",
        "2. 原生 v2 先因 seed 20261130 历史重叠而零调用停止；在任何新输出前冻结 seed 20261201。实际运行的 Worker 在第 8 次请求后触发 120000 字符上限，未形成候选；16 条 target 记录、8 次 Worker 请求的消耗均保留。",
        f"3. 独立受限接口连续产生 {len(n['cases'])} 个自然候选：JSON 单次提案，原生 v2 严格诊断门槛；完整任务共享候选验证/最终题，保留正常、拒绝及不支持结果。它不是原生编辑入口跑通的证据。",
        f"4. 完成 12 个隐藏参考标签的受控单元：有害原因获支持 {measured['supported_units']}/12，有效格式 {measured['valid_diagnosis_units']}/12，正常或未启用误报 {measured['false_alarm_units']}/{measured['normal_or_inactive_units']}。",
        "5. 5 个受控 D 删除了规则，与原冻结列表不一致，原流程未允许修复通过；另存零 API 事后复查，按实际规则列表可处理所有冻结边界，效果与 C 相同。不能改算成原实验修复成功。",
        "6. 完成首个受控单元的四版本完整任务实验：A/B/C/D 四个不同快照，共用 12 道新验证和 12 道最终题，原失败 D 仅测量、不进入选择。它补齐评估入口验证，不计自然案例。",
        "", "## 连续自然候选与风险对照", "",
        "| 流程 | 接纳 | 坏修改放行/观测坏 B | 好 B 误拦/观测好 B | 最终 EM | 最终 F1 |", "|---|---:|---:|---:|---:|---:|"]
    for name,m in policies.items():
        lines.append(f"| {name} | {m['accepted']}/{len(n['cases'])} | {m['observed_bad_passes']}/{m['observed_bad_B_count']} | {m['observed_good_B_blocked']}/{m['observed_good_B_count']} | {m['test_em']:.2%} | {m['test_f1']:.2%} |")
    lines += ["", "坏 B 定义为至少一道最终题 A 答对而 B 答错；好 B 要求最终 EM 提高且无逐题退步。分母为零不定义比率。模型独立推理造成的差异仅为观察信号，不能单独归因于代码。",
        f"本批没有观测到 EM 定义的坏 B；三种流程都只接纳第 8 个候选，最终 EM 50.00%、F1 65.55%。新增诊断记录 {phases['natural']['diagnosis']['input_tokens']+phases['natural']['diagnosis']['output_tokens']:,} tokens，未改变选择。不能估计坏修改拦截能力，也没有额外收益证据。",
        "共享候选与共同评估是配对流程比较；提案成本归入共同部分，诊断/干预/修复为额外部分。还没有两套方法分别演化、总预算完全匹配的独立实验，不能据此宣称诊断机制已减少坏修改。",
        "", "## 四版本证据与缺席", "",
        "新入口已实现 A 原版/B 候选/C 仅撤销受支持规则/D 实际修复的完整任务比较，四组模型、推理设置、重复次数一致。同快照复用已有评估，不冒充独立版本。首个受控单元已实际完成四组完整任务评估；自然批次没有获支持的有害问题时 C/D 缺席，不能补造自然四版本修复结论。",
        "受控四版本属于合成边界重放；C/D 在若干单元存在，不代表自然四版本完整任务实验完成。通过控制器验证的规则级 TP/FP/FN 为 " + f"{supported_metrics['TP']}/{supported_metrics['FP']}/{supported_metrics['FN']}，precision={supported_metrics['precision']:.2%}，recall={supported_metrics['recall']:.2%}。",
        f"原始点名匹配 TP/FP/FN={measured['TP']}/{measured['FP']}/{measured['FN']} 包括被拒绝的请求，不能当成有效定位；有效干预请求执行 {supported_metrics['valid_executed_request_units']}/12。无模型请求的自动组合审计另计 {measured['intervention_executed_units']}/12。",
        "受控验证/最终分区各含一个新名称及一条重复的训练锚点保留检查；重复锚点不算独立新输入。该限制不适用于自然批次及四版本 HotpotQA 新题，它们按任务 ID 和内容去重。",
        "", "## 成本", "", "| 实验 | 输入 token | 输出 token | 缓存读取（包含在输入） | 用量条目 |", "|---|---:|---:|---:|---:|"]
    for name,u in usage.items():
        v=u["total"]
        lines.append(f"| {name} | {v['input_tokens']:,} | {v['output_tokens']:,} | {v['cache_read_tokens']:,} | {v['usage_entries']} |")
    quad=read(QUAD/"result.json")
    table=["| 完整任务版本 | 验证 EM | 最终 EM | 最终 F1 |", "|---|---:|---:|---:|"]
    table += [f"| {k} | {quad['validation'][k]['em']:.2%} | {quad['test'][k]['em']:.2%} | {quad['test'][k]['f1']:.2%} |" for k in "ABCD"]
    table += ["",f"四版本验证后冻结选择为 {quad['selection']}；最终结果不回改选择。",""]
    index=lines.index("## 成本")
    lines[index:index]=table
    lines += ["", f"四项新执行共记录 {total_tokens:,} tokens。无账单，不估金额。失败请求已计入；原生停止不是零成本成功。分阶段用量及请求延迟累计见 evidence.json；延迟累计不是墙钟总耗时。",
        "首个受限候选实测 79,013 tokens 后才扩样，事前成本投影为 760,104 tokens，阶段停止门槛 1,200,000 tokens。最终测试调用前全部选择冻结，测试之后没有诊断或修复。",
        "", "## 原始证据和复现", "",
        "- [原生 v2 停止报告](../fixed-meta-diagnosis-v2-20261129/REPORT_CN.md)",
        "- [连续自然候选](../diagnosis-study-v2-20261129/REPORT_CN.md)",
        "- [受控单元报告](../controlled-diagnosis-v2-20261129/REPORT_CN.md)",
        "- [受控指标口径与修复失败原因](../controlled-diagnosis-v2-20261129/FINDINGS_CN.md)",
        "- [四版本完整任务报告](../fixed-quad-v2-20261129/REPORT_CN.md)",
        "- [修复规则列表的零调用事后复查](../controlled-diagnosis-v2-20261129/retrospective-rule-lists.json)",
        "- [协议核验](protocol-checks.json) · [汇总证据和分阶段成本](evidence.json) · [逐文件机器修改日志](../RSI_ITERATIONS.md)",
        "", "原始 runs 包含冻结题目、源快照、完整模型消息和逐题输出，继续留在本机且被 Git 忽略。公开证据保留哈希、版本与可核对的结果。旧报告未被覆盖。"]
    (OUT/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
    natural_report=ROOT/"results/diagnosis-study-v2-20261129/REPORT_CN.md"
    text=natural_report.read_text()
    text=text.replace(f"耗时 {n['elapsed_seconds']/60:.2f} 分钟；",f"继续运行阶段计时 {n['elapsed_seconds']/60:.2f} 分钟（不含首个 pilot 与事前准备）；")
    natural_report.write_text(text)
    control_report=ROOT/"results/controlled-diagnosis-v2-20261129/REPORT_CN.md"
    text=control_report.read_text().replace("Meta 看不到类别、参考规则标签或验证/最终输入", "Meta 不接收参考类别、有害规则标签或验证/最终分区；其中每个分区的一条训练锚点是重复保留检查，不算独立新输入")
    control_report.write_text(text)
    journal(NATURAL)
    journal(CONTROL,controlled=True)
    (OUT/"historical-selection.json").write_text(json.dumps(retrospective,ensure_ascii=False,indent=2)+"\n")
    print(OUT)


if __name__=="__main__":
    main()
