"""Zero-API reconstruction, history audit, and explicit post-hoc stress probe."""
import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from followup_upstream_diagnosis import FOCAL, verify
from run_upstream_diagnosis import ROOT, MODULE, audit, comparison, digest, dump, grade, load_module


def source_history(parent, tasks, observed):
    task = next(t for t in tasks if t["task_id"] == FOCAL)
    actual = next(e["input"]["text"] for e in observed[FOCAL]["boundary"]["functions"]
                  if e["function"] == "_deterministic_rescues" and e["event"] == "call")
    resources = json.loads((ROOT / "FlashRSI/docs/public/experiment-data/hotpotqa/resources/meta_harness-miniagent.json").read_text())
    meta = json.loads((ROOT / "FlashRSI/docs/public/experiment-data/hotpotqa/meta_harness.json").read_text())["agents"]["miniagent"]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for trial in meta["method"]["trials"]:
            sid = trial["node"]["id"]
            ref = resources["states"][sid]["files"].get(MODULE)
            source = resources["texts"].get(ref, "")
            file = Path(directory) / f"step_{trial['step']}.py"
            file.write_text(source)
            module = load_module(file)
            present = hasattr(module, "_deterministic_rescues")
            rescue = module._deterministic_rescues(task["context"], task["question"], actual) if present else None
            output = rescue or actual
            rows.append({"step_zero_based": trial["step"], "snapshot_id": sid,
                "source_sha256": digest(source.encode()), "has_deterministic_rescues": present,
                "has_first_name_function": hasattr(module, "_first_name_in_conjunction"),
                "input": actual, "output": output, "metrics": grade(output, task),
                "worker_reason_excerpt": trial["workerNoteExcerpt"]})
    return {"scope": "retrospective function-boundary replay; not historical full-agent outcomes",
        "task_id": FOCAL, "input_origin": "actual observed selected-version post-side-model boundary",
        "initial_snapshot_id": resources["initialId"], "selected_snapshot_id": resources["selectedId"],
        "first_observed_introduction_zero_based_step": next(r["step_zero_based"] for r in rows if r["has_first_name_function"]),
        "versions": rows}


async def validate(parent):
    verify(parent)
    tasks = json.loads((parent / "tasks.sealed.json").read_text())
    observed = {t["task_id"]: json.loads((parent / f"observed/{t['task_id']}.json").read_text()) for t in tasks}
    original_path = (parent / "source/original.py").resolve()
    repaired_path = (parent / "followup/repaired.py").resolve()
    followup = json.loads((parent / "followup/repair.evaluated.json").read_text())
    learning = [t for t in tasks if t["role"] == "learning" or t["task_id"] == FOCAL]
    remaining = [t for t in tasks if t not in learning]
    comparisons = {}
    for name, group in (("learning", learning), ("remaining", remaining)):
        b = await audit(original_path, group, observed)
        d = await audit(repaired_path, group, observed)
        checked = comparison(b, d)
        if checked != followup[name+"_comparison"]:
            raise ValueError("Recorded comparison differs from zero-API reconstruction")
        comparisons[name] = checked
    focal_task = next(t for t in tasks if t["task_id"] == FOCAL)
    pre_rule = next(e["input"]["text"] for e in observed[FOCAL]["boundary"]["functions"]
                    if e["function"] == "_deterministic_rescues" and e["event"] == "call")
    question = "Who make up the leading cast of the film remade as Beautiful Accident?"
    stress = {"kind": "posthoc_function_boundary_probe_not_new_full_model_rollout", "question": question,
              "fixed_input": pre_rule, "input_origin": "actual recorded post-side answer", "variants": {}}
    for label, path in (("B", original_path), ("D", repaired_path)):
        module = load_module(path)
        output = module._deterministic_rescues(focal_task["context"], question, pre_rule) or pre_rule
        stress["variants"][label] = {"output": output, "metrics": grade(output, focal_task)}
    return {"api_requests": 0, "audit_script_sha256": digest(Path(__file__).read_bytes()),
            "freeze_checks_passed": True, "comparisons_match_server": comparisons,
            "source_history": source_history(parent, tasks, observed), "posthoc_plural_probe": stress}


def journal(parent, checked):
    root = parent / "followup"
    decision = json.loads((root / "repair.selection.json").read_text())
    verified = json.loads((root / "diagnosis.evaluated.json").read_text())
    origin = checked["source_history"]
    first = origin["versions"][origin["first_observed_introduction_zero_based_step"]]
    new_questions = json.loads((root / "new-question-checks.json").read_text())
    return "\n".join([
        "# 原作者真实修改与开发修复日志", "",
        "候选代码由原作者实验中的 Worker 生成；本轮人工选择分析对象、增加观测和定义干预，模型生成修复。完整原作者历史输出未公开，不能重造其逐题结果。", "",
        "## 机制首次出现：第3个候选（step 2）", "",
        f"候选版本：`{first['snapshot_id']}`；文件：`{MODULE}`。", "",
        "机器当时的理由摘录：", "", "> Singular `who` questions listing two names → keep the first person.", "",
        "实际代码对 who 开头的问题尝试截断双人答案，未证明题目只要求一个人。本轮同一真实答案边界重放：前2个候选没有这项 rescue；从第3个至第10个候选均只留下第一位演员。这是函数边界重放，不是当年完整 Agent 每轮的答案记录。", "",
        "## 第一阶段：保留未修复结果", "",
        "事前划分的7条学习输入没有提供受支持的有害预测，模型返回无问题，未生成D。真实受损的双人题位于当时检查集。本结果完整保留，没有改写成一次盲测成功。", "",
        "## 第二阶段：公开错误后的开发修复", "",
        f"原作者选中版本：`{origin['selected_snapshot_id']}`。", "",
        f"源码内容哈希：`{decision['original_source_sha256']}` → `{decision['repaired_source_sha256']}`；该内容哈希不是新建的完整 AgentSnapshot ID。", "",
        "模型修改理由（原文）：", "", decision["reason"], "",
        "```diff", (root / "repair.diff").read_text(), "```", "",
        "事前预测和控制器执行：", "", "```json", json.dumps(verified["audit"]["hypotheses"], ensure_ascii=False, indent=2), "```", "",
        "学习集选择：", "", "```json", json.dumps(decision["learning_comparison"], ensure_ascii=False, indent=2), "```", "",
        f"选择是否接受：{decision['accepted']}。选择后才执行D在新问法上的检查，结果没有反馈给修复模型。", "",
        "|新问法单元|原代码 B EM|修复 D EM|", "|---|---:|---:|",
        *[f"|{r['task_id']}|{r['B']['exact_match']}|{r['D']['exact_match']}|" for r in new_questions], "",
        "## 失败仍然保留", "",
        "另一道新问法仍答错；它的原始模型草稿已经漏人，不能算此截断规则新造成的错误。另在看过补丁后以新的复数问法做零API函数边界探针，D仍截掉第二个人，说明白名单修复尚未覆盖其他表达。没有再人工修补或追加付费重试。", "",
        "后续应检查是否真的有唯一答案依据，不能把未识别为复数直接当成单数；同时保留原规则真正有用的反例，再使用新题和新问法评估。", "",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    checked = asyncio.run(validate(args.parent))
    dump(args.output, checked)
    if args.journal:
        with args.journal.open("x") as stream:
            stream.write(journal(args.parent, checked))
