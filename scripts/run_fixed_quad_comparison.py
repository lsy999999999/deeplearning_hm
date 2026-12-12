"""Full-task four-version comparison; no proposals, diagnoses or repairs.

Use the first chronologically collected controlled unit. Its failed original
repair gate remains failed; D is measured as a distinct, frozen model artifact.
"""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from filelock import FileLock

from run_experiment import ROOT,configured,settings
from run_diagnosis_study_v2 import prepare,select
from run_continuous_diagnosis import Study,read,scores
from report_continuous_diagnosis import canonical_usage
from public_evidence import public_evidence
from flashrsi.core import Snapshot


def export(root):
    d=read(root/"result.json")
    out=ROOT/"results"/root.name.replace("_","-")
    out.mkdir(parents=True,exist_ok=True)
    plan=read(root/"plan.json")
    (out/"evidence.json").write_text(json.dumps(public_evidence({"plan":plan,**d,"usage":canonical_usage(root),"exposure":read(root/"exposure.json")}),ensure_ascii=False,indent=2)+"\n")
    lines=["# A/B/C/D：四版本完整任务对照","",
        "来源为事先按单元编号选定的第一个受控单元 unit-00：A 初始 MiniAgent，B 人工注入规则，C 控制器仅撤销有害规则，D Meta 生成的实际修复文件。四个快照不同；C/D 的有效规则相同，D 没有超越撤销的机制创新。",
        "D 在原受控协议中因规则列表不一致而复评失败，该结果不改写。本实验只对冻结的真实代码另做完整任务评估；不是自然候选修复成功的证据。",
        "四组共用 12 道新验证、12 道最终 HotpotQA 题，模型、temperature 0、thinking disabled、最多 3 轮、输出上限 2600、SDK 重试 0、重复一次。题目与历史曝光及在运行自然批次的全部冻结题去重。",
        "验证选择仅采用严格 EM 提升且逐题零退步的 B/C；原协议未通过的 D 只测量、不进入部署选择。选择冻结后再评估所有四个版本的最终题；此后没有模型修复。",
        "", "| 版本 | 验证 EM | 验证 F1 | 最终 EM | 最终 F1 |", "|---|---:|---:|---:|---:|"]
    for k in "ABCD":
        a,b=d["validation"][k],d["test"][k]
        lines.append(f"| {k} | {a['em']:.2%} | {a['f1']:.2%} | {b['em']:.2%} | {b['f1']:.2%} |")
    u=canonical_usage(root)["total"]
    lines += ["",f"验证后冻结选择：{d['selection']}。输入 {u['input_tokens']:,}，输出 {u['output_tokens']:,}，缓存读取 {u['cache_read_tokens']:,}（已含在输入），用量条目 {u['usage_entries']}；无账单，不估金额。",
        f"运行阶段耗时 {d['elapsed_seconds']/60:.2f} 分钟。逐题输出、EM/F1 与版本绑定见 evidence.json；完整上下文留在本机 runs。",
        "不同版本含独立模型推理，即使纯规则行为相同也可能得到不同分数；不把重跑波动归因为修复。最终题不用于重选或回改。"]
    (out/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
    return out


async def run(args,values):
    root=args.output.resolve()
    if (root/"result.json").exists():
        print(export(root)); return
    config=configured(args.config,values)
    for name in ("trajectories","snapshots","working","cache"):
        (root/name).mkdir(parents=True,exist_ok=True)
    # Three slots produce the predeclared 8/12/12 partition. No training calls.
    a=await prepare(config,root,3)
    study=Study(a,config,root)
    source=read(args.source/"result.json")["cases"][0]
    versions={k:source[k] for k in "ABCD"}
    if not all(versions.values()) or len(set(versions.values()))!=4:
        raise ValueError("First controlled unit must supply four distinct saved snapshots")
    for k,identity in versions.items():
        snapshot=Snapshot.load(args.source/"snapshots"/(identity+".json"))
        if a._variant_problem(snapshot):
            raise ValueError(f"Invalid runtime for arm {k}")
        a._save_snapshot(snapshot)
    study.save("plan.json",{"protocol":"controlled-source-four-version-full-task-v1","source_unit":"unit-00",
        "source_result_sha256":hashlib.sha256((args.source/"result.json").read_bytes()).hexdigest(),
        "versions":versions,"all_snapshots_distinct":True,"actual_C_D_rules_behavior_equivalent":True,
        "original_D_learning_gate_passed":source["repair_eligible"],"D_measurement_only_not_eligible_for_selection":True,
        "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest(),"repeats":1,"validation":12,"test":12,
        "selection":"A unless B/C strictly improves validation EM with zero per-task regressions; D measurement only",
        "test_feedback_to_repair":False,"scope":"full tasks, controlled-source versions; no natural repair claim"})
    start=time.monotonic()
    validation={}
    for k,identity in versions.items():
        validation[k]=scores(await study.evaluate(Snapshot.load(root/"snapshots"/(identity+".json")),a.benchmark.dev,"quad_validation_"+k))
        print(f"Validation {k}: {validation[k]['em']:.2%}",flush=True)
    choice=select(validation,False)["enhanced"]
    freeze={"selection":choice,"validation":validation,"versions":versions,"test_started_after_selection":True}
    study.save("selection-freeze.json",freeze)
    tests={}
    for k,identity in versions.items():
        tests[k]=scores(await study.evaluate(Snapshot.load(root/"snapshots"/(identity+".json")),a.benchmark.test,"quad_final_test_"+k))
        print(f"Final test {k}: {tests[k]['em']:.2%}",flush=True)
    # Preserve task outputs without dataset contexts in the public artifact.
    rows=[]
    for path in sorted((root/"trajectories").glob("*.json")):
        record=read(path)
        if "trajectories" not in record:
            continue
        rows.append({"record":path.name,"snapshot_id":record["snapshot_id"],"per_task":[{
            "task_id":t["task"]["task_id"],"expected":t["task"]["ground_truth"],"output":t["output"],"metrics":t["metrics"],"status":t["status"]} for t in record["trajectories"]]})
    study.save("result.json",{"status":"finished",**freeze,"test":tests,"elapsed_seconds":time.monotonic()-start,"per_task_records":rows})
    print(export(root),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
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
