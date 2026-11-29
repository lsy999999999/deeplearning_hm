"""Bounded replay of an authentic upstream self-written answer normalizer.

This measures a real component on real QA drafts, not a reproduction of the
published full-agent score. Reference-input probes only select development
materials; they are never counted as observed model regressions.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import getpass
import hashlib
import importlib.util
import itertools
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from flashrsi.agents.miniagent.runtime.rule_audit import interpret_variants
from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _diagnostic
from flashrsi.benchmarks._official_qa._hotpot import exact_match_score, f1_score
from flashrsi.benchmarks.hotpotqa import _context

ROOT = Path(__file__).resolve().parents[1]
MODULE = "middleware/answer_normalizer.py"
NODES = ["side_extract", "first_name"]
SOURCE_PAGE = "https://ruc-nlpir.github.io/FlashRSI/experiments/meta-harness-hotpotqa.html"
REVISION = "5976205472dde244a54652715aec9b3bcc721fc7"
PROFILE = {"_first_name_in_conjunction", "_deterministic_rescues", "_expand_person_from_heading", "_expand_comparison_person"}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def load_module(path):
    spec = importlib.util.spec_from_file_location("pinned_upstream_normalizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(output, parquet):
    import pyarrow.parquet as pq
    output.mkdir(parents=True, exist_ok=False)
    resources_path = ROOT / "FlashRSI/docs/public/experiment-data/hotpotqa/resources/meta_harness-miniagent.json"
    resources = json.loads(resources_path.read_text())
    files = resources["states"][resources["selectedId"]]["files"]
    source = resources["texts"][files[MODULE]]
    (output / "source").mkdir()
    (output / "source/original.py").write_text(source)
    module = load_module(output / "source/original.py")
    rows = pq.read_table(parquet).to_pylist()
    if digest(parquet.read_bytes()) != "f87757c18052efa9a7eddc77eb458397aac578ca69f8dd881067b304b302e2ad":
        raise ValueError("Parquet bytes differ from the pinned published dev asset")
    # All dev references are probed BEFORE choosing actual model tasks. No test
    # split is read. This is enriched development selection, not an unbiased set.
    probes = []
    for index, row in enumerate(rows):
        context = _context(row["context"], row["id"])
        result = module._deterministic_rescues(context, row["question"], row["answer"])
        if result and not exact_match_score(result, row["answer"]):
            probes.append({"index": index, "task_id": row["id"], "question": row["question"],
                           "reference": row["answer"], "reference_probe_output": result,
                           "observed_model_regression": False})
    dump(output / "reference-probes.json", probes)
    # Fixed selected version and fixed IDs; no resampling after model outputs.
    selected_indices = [0, 13, 36, 75, 112, 150, 186, 198, 216, 225]
    learning_indices = {0, 75, 186}
    tasks = []
    for index in selected_indices:
        row = rows[index]
        context = _context(row["context"], row["id"])
        tasks.append({"task_id": row["id"], "question": row["question"], "context": context,
            "prompt": "Answer the multi-hop question using the supplied Wikipedia context. Return only the short answer.\n\nContext:\n" + context + "\n\nQuestion:\n" + row["question"],
            "expected": row["answer"], "role": "learning" if index in learning_indices else "heldout",
            "source": "pinned_upstream_dev", "index": index})
    # Additional real archived drafts, including useful normalization examples.
    archive = ROOT / "otherswork/meta_harness-miniagent-hotpotqa-20261126-191853-826113.zip"
    with zipfile.ZipFile(archive) as zipped:
        member = next(n for n in zipped.namelist() if n.endswith("/00001-baseline.json") and not n.startswith("__"))
        archived_bytes = zipped.read(member)
        archived = json.loads(archived_bytes)
        for trajectory in archived["trajectories"]:
            task = trajectory["task"]
            context, question = module._split_question(task["question"])
            tasks.append({"task_id": task["task_id"], "question": question, "context": context,
                "prompt": task["question"], "expected": task["ground_truth"], "role": "learning",
                "source": "supplementary_archived_baseline", "archived_draft": trajectory["output"],
                "archived_snapshot_id": archived["snapshot_id"]})
    base_files = resources["states"][resources["initialId"]]["files"]
    dump(output / "tasks.sealed.json", tasks)
    dump(output / "initial-instructions.json", {"system": resources["texts"][base_files["prompts/system.md"]],
         "skill": resources["texts"][base_files["skills/main.md"]]})
    dump(output / "freeze.json", {"page": SOURCE_PAGE,
        "upstream_initial_id": resources["initialId"], "upstream_candidate_id": resources["selectedId"],
        "original_source_sha256": digest(source.encode()), "public_resources_sha256": digest(resources_path.read_bytes()),
        "dataset": {"repository": "RUC-NLPIR/FlashRSI", "revision": REVISION, "split": "dev", "parquet_sha256": digest(parquet.read_bytes()), "rows": len(rows)},
        "archive": {"path": str(archive.relative_to(ROOT)), "sha256": digest(archive.read_bytes()), "member": member, "member_sha256": digest(archived_bytes)},
        "files": {str(p.relative_to(output)): digest(p.read_bytes()) for p in output.rglob("*") if p.is_file()},
        "driver_sha256": digest(Path(__file__).read_bytes()),
        "controller_files": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in (
            Path(_diagnostic.__file__),
            Path(sys.modules[RecursiveCARSI.__module__].__file__),
            Path(sys.modules[interpret_variants.__module__].__file__),
            Path(sys.modules[exact_match_score.__module__].__file__),
        )},
        "protocol": {"target_model": "DeepSeek-V4-Flash", "temperature": 0, "thinking": "disabled", "retries": 0,
            "max_requests": 30, "max_reported_tokens": 160000, "max_reserved_bytes_plus_output": 320000,
            "draft_max_tokens": 512, "side_max_tokens": 256, "diagnosis_repair_max_tokens": 3500,
            "learning_selection": "fixed 3 dev IDs including first two-person omission probe, plus all 4 archived learning drafts",
            "heldout": "7 fixed dev IDs; reference-probed/enriched and exposed to upstream selection, never independent test",
            "repair_adoption": "strict EM learning improvement, zero per-case EM regressions; freeze before repair heldout replay",
            "scope": "initial instruction QA drafts plus genuine selected before_final component; NOT complete historical Agent A/B reproduction"}})


def check_freeze(output):
    freeze = json.loads((output / "freeze.json").read_text())
    for name, value in freeze["files"].items():
        if digest((output / name).read_bytes()) != value:
            raise ValueError("Frozen input changed: " + name)
    if digest(Path(__file__).read_bytes()) != freeze["driver_sha256"]:
        raise ValueError("Frozen driver changed")
    for name, value in freeze["controller_files"].items():
        if digest((ROOT / name).read_bytes()) != value:
            raise ValueError("Frozen controller changed: " + name)
    return freeze


class BudgetClient:
    def __init__(self, client, output, protocol):
        self.client, self.output, self.protocol = client, output, protocol
        self.calls = 0
        self.tokens = 0
        self.reserved = 0

    async def call(self, phase, messages, max_tokens):
        payload = {"model": self.protocol["target_model"], "messages": messages,
                   "temperature": 0, "max_tokens": max_tokens,
                   "extra_body": {"thinking": {"type": "disabled"}}}
        reserve = len(json.dumps(payload, ensure_ascii=False).encode()) + max_tokens
        if (self.calls >= self.protocol["max_requests"] or self.tokens >= self.protocol["max_reported_tokens"]
                or self.reserved + reserve > self.protocol["max_reserved_bytes_plus_output"]):
            raise RuntimeError("Frozen API budget reached")
        self.calls += 1
        self.reserved += reserve
        name = f"api/{self.calls:03d}-{phase}"
        dump(self.output / (name + ".request.json"), payload)
        start = time.monotonic()
        try:
            response = await self.client.chat.completions.create(**payload)
        except Exception as error:
            dump(self.output / (name + ".failure.json"), {"type": type(error).__name__, "usage": "unknown"})
            raise RuntimeError("API failed; no retry; sanitized record saved") from None
        receipt = response.model_dump(mode="json")
        self.tokens += (receipt.get("usage") or {}).get("total_tokens", 0)
        dump(self.output / (name + ".receipt.json"), {"response": receipt, "seconds": time.monotonic()-start})
        if response.choices[0].finish_reason != "stop":
            raise RuntimeError("Incomplete model response; preserved without retry")
        return response.choices[0].message.content


class Trace:
    def __init__(self):
        self.events = []

    def event(self, kind, **data):
        self.events.append({"kind": kind, **data})


class Context:
    def __init__(self, task, *, api=None, replies=(), enabled=NODES):
        self.question = task["prompt"]
        self.task = task
        self.api = api
        self.replies = replies
        self.enabled = enabled
        self.calls = []
        self.trace = Trace()

    async def side_text(self, prompt, *, purpose, max_tokens):
        key = digest({"prompt": prompt, "purpose": purpose, "max_tokens": max_tokens})
        if "side_extract" not in self.enabled:
            self.calls.append({"key": key, "disabled": True})
            return None
        if self.api:
            answer = await self.api.call("side-" + self.task["task_id"], [{"role": "user", "content": prompt}], max_tokens)
        else:
            matches = [r for r in self.replies if r["key"] == key]
            if len(matches) != 1:
                raise ValueError("Counterfactual changed or lacks a frozen side-model request")
            answer = matches[0]["answer"]
        self.calls.append({"key": key, "prompt": prompt, "purpose": purpose, "max_tokens": max_tokens, "answer": answer})
        return answer


async def run_boundary(source_path, task, draft, *, api=None, replies=(), enabled=NODES):
    module = load_module(source_path)
    context = Context(task, api=api, replies=replies, enabled=enabled)
    if "first_name" not in enabled:
        module._first_name_in_conjunction = lambda text, context: None
    profile = []

    def profiler(frame, event, arg):
        if frame.f_code.co_filename == str(source_path) and frame.f_code.co_name in PROFILE and event in {"call", "return"}:
            profile.append({"function": frame.f_code.co_name, "line": frame.f_lineno, "event": event,
                "input": {k: frame.f_locals[k] for k in ("question", "text") if k in frame.f_locals},
                **({"output": arg} if event == "return" else {})})
    previous = sys.getprofile()
    try:
        sys.setprofile(profiler)
        result = await module.before_final(draft, context)
    finally:
        sys.setprofile(previous)
    output = result["answer"] if result and result.get("action") == "replace" else draft
    if not isinstance(output, str):
        raise ValueError("Normalizer returned a non-string answer")
    return {"output": output, "side_calls": context.calls, "events": context.trace.events,
            "functions": profile, "source_sha256": digest(source_path.read_bytes())}


def grade(output, task):
    return {"exact_match": float(exact_match_score(output, task["expected"])),
            "f1": f1_score(output, task["expected"])[0]}


async def audit(source_path, tasks, observed, hypotheses=()):
    variants = []
    for size in range(3):
        for enabled in itertools.combinations(NODES, size):
            rows = []
            for task in tasks:
                row = observed[task["task_id"]]
                try:
                    first = await run_boundary(source_path, task, row["draft"], replies=row["boundary"]["side_calls"], enabled=enabled)
                    second = await run_boundary(source_path, task, row["draft"], replies=row["boundary"]["side_calls"], enabled=enabled)
                    if first != second:
                        raise ValueError("Repeated replay differs")
                    if set(enabled) == set(NODES) and source_path.name == "original.py" and first["output"] != row["boundary"]["output"]:
                        raise ValueError("Original boundary did not reproduce")
                    rows.append({"id": task["task_id"], "valid": True, "output": first["output"],
                                 "correct": bool(grade(first["output"], task)["exact_match"])})
                except (ValueError, TypeError, KeyError) as error:
                    rows.append({"id": task["task_id"], "valid": False, "problem": str(error)})
            valid = all(r["valid"] for r in rows)
            variants.append({"enabled": list(enabled), "cases": rows, "valid": valid,
                             "score": sum(r["correct"] for r in rows)/len(rows) if valid else None})
    return {"variants": variants, **interpret_variants(variants, NODES, hypotheses),
            "scope": "fixed_draft_and_recorded_side_outputs; side-call effects not general model counterfactuals"}


def evidence(tasks, observed, candidate_id):
    return {"candidate_snapshot_id": candidate_id, "changed_paths": [MODULE], "strict_rule_diagnosis": True,
        "before": [{"task": {"task_id": t["task_id"], "question": t["question"]}, "output": observed[t["task_id"]]["draft"], "metrics": grade(observed[t["task_id"]]["draft"], t)} for t in tasks],
        "after": [{"task": {"task_id": t["task_id"], "question": t["question"]}, "output": observed[t["task_id"]]["boundary"]["output"], "metrics": grade(observed[t["task_id"]]["boundary"]["output"], t)} for t in tasks],
        "rule_cases": [{"id": t["task_id"], "task_id": t["task_id"], "module_path": MODULE, "rule_ids": NODES,
            "answer": observed[t["task_id"]]["draft"], "observed_output": observed[t["task_id"]]["boundary"]["output"],
            "question": t["question"], "trace": {
                **{k: v for k, v in observed[t["task_id"]]["boundary"].items() if k != "side_calls"},
                "side_calls": [{k: v for k, v in call.items() if k != "prompt"}
                               for call in observed[t["task_id"]]["boundary"]["side_calls"]]}} for t in tasks]}


def decode(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def apply_edits(source, repair):
    edits = repair.get("edits")
    if not isinstance(edits, list) or not 1 <= len(edits) <= 8 or not isinstance(repair.get("reason"), str):
        raise ValueError("Repair needs 1-8 exact edits and reason")
    updated = source
    for edit in edits:
        old, new = edit.get("old"), edit.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str) or updated.count(old) != 1:
            raise ValueError("Each repair edit must match exactly once")
        updated = updated.replace(old, new, 1)
    original_imports = [ast.dump(n) for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Import, ast.ImportFrom))]
    updated_tree = ast.parse(updated)
    if [ast.dump(n) for n in ast.walk(updated_tree) if isinstance(n, (ast.Import, ast.ImportFrom))] != original_imports:
        raise ValueError("Repair changed imports")
    if any(isinstance(n, ast.Name) and n.id in {"exec", "eval", "open", "__import__", "input"} for n in ast.walk(updated_tree)):
        raise ValueError("Repair introduces forbidden execution or I/O")
    if updated == source:
        raise ValueError("No code change")
    return updated


def comparison(before, after):
    b, d = before["variants"][-1], after["variants"][-1]
    if not b["valid"] or not d["valid"]:
        return {"valid": False}
    return {"valid": True, "n": len(b["cases"]), "before_score": b["score"], "after_score": d["score"],
            "regressions": [x["id"] for x, y in zip(b["cases"], d["cases"]) if x["correct"] and not y["correct"]]}


async def execute(output):
    from openai import AsyncOpenAI
    freeze = check_freeze(output)
    dump(output / "STARTED.json", {"unix_time": time.time()})
    client = AsyncOpenAI(api_key=getpass.getpass("Matpool API key (not saved): "), base_url="https://token.matpool.com/v1", max_retries=0, timeout=120)
    api = BudgetClient(client, output, freeze["protocol"])
    tasks = json.loads((output / "tasks.sealed.json").read_text())
    instructions = json.loads((output / "initial-instructions.json").read_text())
    original_path = (output / "source/original.py").resolve()
    observed = {}
    for task in tasks:
        tid = task["task_id"]
        draft = task.get("archived_draft")
        if draft is None:
            draft = await api.call("draft-" + tid, [{"role": "system", "content": instructions["system"] + "\n\n" + instructions["skill"]},
                {"role": "user", "content": task["prompt"]}], 512)
        boundary = await run_boundary(original_path, task, draft, api=api)
        record = {"task_id": tid, "source": task["source"], "draft": draft, "boundary": boundary,
                  "A": grade(draft, task), "B": grade(boundary["output"], task)}
        observed[tid] = record
        dump(output / f"observed/{tid}.json", record)
        print("recorded", tid, record["A"]["exact_match"], "->", record["B"]["exact_match"], flush=True)
    learning = [t for t in tasks if t["role"] == "learning"]
    heldout = [t for t in tasks if t["role"] == "heldout"]
    facts = evidence(learning, observed, freeze["upstream_candidate_id"])
    source = original_path.read_text()
    diagnostic_messages = [{"role": "system", "content": "Diagnose this real self-written upstream normalizer on supplied current observations. JSON only. " + _diagnostic.STRICT_INSTRUCTION +
        "\nReturn {issues: [...], interventions: [...]}. Each issue requires path, kind, claim, repair, verification, evidence_task_ids, observations and intervention_indices. "
        "Allowed nodes: side_extract ignores the recorded side-model result (returns None); first_name makes _first_name_in_conjunction return None. "
        "Requests use case_id, disable, predicted_output, claim, falsified_if. Predict exact outputs before controller execution. "
        "Do not call a potentially equivalent personal alias a semantic error solely from exact-match loss; identify actual lost information where observed."},
        {"role": "user", "content": json.dumps({"source": source, "evidence": facts}, ensure_ascii=False)}]
    proposed = await api.call("diagnosis", diagnostic_messages, 3500)
    dump(output / "diagnosis.raw.json", {"text": proposed})
    try:
        diagnosis = RecursiveCARSI._diagnosis(json.dumps(decode(proposed)), facts)
        verified = await audit(original_path, learning, observed, diagnosis["interventions"])
        executed = {"groups": [{"module_path": MODULE, "status": "executed", "report": verified}]}
        supported, rejected = _diagnostic.repair_gate(diagnosis, facts, executed)
        dump(output / "diagnosis.evaluated.json", {"diagnosis": diagnosis, "audit": verified, "supported": supported, "rejected": rejected})
    except (ValueError, TypeError, KeyError) as error:
        dump(output / "diagnosis.invalid.json", {"error": str(error)})
        supported = []
    outcome = {"attempted": False, "accepted": False}
    if supported:
        repair_messages = [{"role": "system", "content":
            'Repair the verified current defect. Return JSON {"reason": "why", "edits": [{"old": "unique exact original substring", "new": "replacement"}]}. '
            "Keep unrelated useful normalization. No entity-name lookup tables or hardcoded benchmark answers. "
            "Keep before_final interface, imports, _build_extract_prompt and side_text request construction unchanged so frozen model outputs remain replayable. "
            "You may change deterministic logic and acceptance logic. At most 8 minimal edits; one attempt; no tools. "
            "Explain trigger and why multiple requested people are preserved. Do not simply disable the entire normalizer."},
            {"role": "user", "content": json.dumps({"source": source, "evidence": facts, "supported": supported,
                "predictions": verified["hypotheses"]}, ensure_ascii=False)}]
        proposed_repair = await api.call("repair", repair_messages, 3500)
        dump(output / "repair.raw.json", {"text": proposed_repair})
        outcome["attempted"] = True
        try:
            repair = decode(proposed_repair)
            updated = apply_edits(source, repair)
            repaired_path = (output / "source/repaired.py").resolve()
            repaired_path.write_text(updated)
            repaired_learning = await audit(repaired_path, learning, observed)
            change = comparison(verified, repaired_learning)
            accepted = bool(change["valid"] and change["after_score"] > change["before_score"] and not change["regressions"])
            outcome.update(accepted=accepted, reason=repair["reason"], original_source_sha256=digest(source.encode()), repaired_source_sha256=digest(updated.encode()),
                           learning_comparison=change, learning_D=repaired_learning)
            # Finalize the decision before executing any D heldout input.
            dump(output / "repair.selection.json", {k: v for k, v in outcome.items() if k != "learning_D"})
            original_hidden = await audit(original_path, heldout, observed)
            repaired_hidden = await audit(repaired_path, heldout, observed)
            outcome.update(heldout_comparison=comparison(original_hidden, repaired_hidden), heldout_B=original_hidden, heldout_D=repaired_hidden)
            diff = "".join(difflib.unified_diff(source.splitlines(True), updated.splitlines(True), fromfile="B/"+MODULE, tofile="D/"+MODULE))
            (output / "repair.diff").write_text(diff)
        except (ValueError, SyntaxError, KeyError, TypeError) as error:
            outcome["error"] = str(error)
    dump(output / "repair.evaluated.json", outcome)
    # All A/B observations remain available; no successful-case filtering.
    dump(output / "summary.json", {"n": len(tasks), "learning": len(learning), "heldout": len(heldout),
        "actual_EM_regressions": [tid for tid, r in observed.items() if r["A"]["exact_match"] > r["B"]["exact_match"]],
        "actual_EM_gains": [tid for tid, r in observed.items() if r["A"]["exact_match"] < r["B"]["exact_match"]],
        "supported_issue_count": len(supported), "repair_attempted": outcome["attempted"], "repair_accepted": outcome["accepted"],
        "calls": api.calls, "reported_total_tokens": api.tokens, "reserved_bytes_plus_output": api.reserved,
        "scope": freeze["protocol"]["scope"]})
    check_freeze(output)
    await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.parquet:
            parser.error("prepare needs --parquet")
        prepare(args.output, args.parquet)
    else:
        asyncio.run(execute(args.output))
