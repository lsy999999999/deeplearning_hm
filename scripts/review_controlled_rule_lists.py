"""Zero-API, post-hoc replay of actual repaired rule lists.

Preserves the original rejection and selection. This does not retroactively
turn a failed original repair check into a successful prospective experiment.
"""

import argparse
import ast
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from run_experiment import ROOT
from run_continuous_diagnosis import read
from run_controlled_diagnosis_v2 import FIXTURE, load_module, observed, task
from flashrsi.algorithms.recursive_ca_rsi import _mechanism
from flashrsi.benchmarks import HotpotQA
from flashrsi.core import Snapshot


def literal_rule_ids(source):
    tree = ast.parse(source)
    assignments = [n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "AUDIT_RULES" for t in n.targets)]
    value = assignments[-1]
    if not isinstance(value, ast.List):
        raise ValueError("Actual repaired list is not a supported explicit list")
    ids = []
    for entry in value.elts:
        if not isinstance(entry, ast.Call) or not entry.args or not isinstance(entry.args[0], ast.Constant) or not isinstance(entry.args[0].value, str):
            raise ValueError("Cannot read rule ID without executing an expression")
        ids.append(entry.args[0].value)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Need nonempty unique actual rule IDs")
    return ids


async def review(root):
    units = load_module(FIXTURE).units()
    result = read(root/"result.json")
    benchmark = HotpotQA({"mode":"context", "scoring":"official"})
    all_tasks = tuple(task(r) for u in units for group in u["splits"].values() for r in group)
    benchmark._splits = {"train":all_tasks,"dev":(),"test":()}
    benchmark._tasks_by_id = {t.task_id:t for t in all_tasks}
    a = SimpleNamespace(benchmark=benchmark,_run_dir=root)
    output = []
    for u, record in zip(units,result["cases"],strict=True):
        if not record["D"]:
            continue
        candidate = Snapshot.load(root/"snapshots"/(record["B"]+".json"))
        repaired = Snapshot.load(root/"snapshots"/(record["D"]+".json"))
        module = "middleware/controlled.py"
        ids = literal_rule_ids(repaired.files[module].content.decode())
        rows = []
        for role, inputs in u["splits"].items():
            current = observed(a,candidate,u,inputs,module,root/"fixtures"/(u["id"]+".py"))
            cases,_ = _mechanism.collect_cases(candidate,current,16)
            actual_cases = [{**c,"rule_ids":ids} for c in cases]
            replay = await _mechanism.audit(a,repaired,actual_cases,[],require_reproduction=False)
            rows.append({"role":role,"actual_rule_ids":ids,"replay":replay})
        output.append({"unit":u["id"],"B":record["B"],"C":record["C"],"D":record["D"],
            "original_repair_accepted":record["repair_eligible"],"rule_ids_before":u["rule_ids"],"rule_ids_after":ids,
            "candidate_module_sha256":hashlib.sha256(candidate.files[module].content).hexdigest(),
            "repair_module_sha256":hashlib.sha256(repaired.files[module].content).hexdigest(),"roles":rows})
    return {"scope":"post_hoc_changed_rule_list_replay_not_original_acceptance_or_new_model_experiment",
        "model_calls":0,"changed_original_selections":False,"driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_result_sha256":hashlib.sha256((root/"result.json").read_bytes()).hexdigest(),"cases":output}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise SystemExit("Preserve the existing retrospective review")
    result=asyncio.run(review(args.run.resolve()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(f"Reviewed {len(result['cases'])} actual repaired lists; zero model calls")
