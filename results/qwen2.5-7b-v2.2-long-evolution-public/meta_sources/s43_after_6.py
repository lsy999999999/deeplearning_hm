"""Improved executable Meta strategy. All subsequent versions are model-authored."""

import re
import math


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return default


def _domain_of(record):
    domain = record.get("domain")
    if isinstance(domain, str) and domain:
        return domain
    task_id = record.get("task_id")
    if isinstance(task_id, str) and ":" in task_id:
        return task_id.split(":", 1)[0]
    return "unknown"


def _risk_score(record):
    em = _safe_float(record.get("em"), 0.0)
    entropy = _safe_float(record.get("answer_span_entropy"), 0.0)
    delta = _safe_float(record.get("delta_entropy"), 0.0)
    score = 0.0
    if em < 0.5:
        score += 1.0 - em
    if entropy > 0.05:
        score += min(entropy, 1.0)
    if delta > 0.05:
        score += min(delta, 1.0)
    return score


def select_learning_cases(train_records, max_cases=12):
    if not train_records:
        return []
    records = list(train_records)
    by_domain = {}
    for record in records:
        domain = _domain_of(record)
        by_domain.setdefault(domain, []).append(record)
    domains = sorted(by_domain.keys())
    per_domain = max(1, max_cases // max(1, len(domains)))
    selected = []
    for domain in domains:
        domain_records = by_domain[domain]
        domain_records.sort(key=lambda r: (-_risk_score(r), _safe_float(r.get("em"), 0.0), r.get("task_id", "")))
        selected.extend(domain_records[:per_domain])
    if len(selected) < max_cases:
        remaining = [r for r in records if r not in selected]
        remaining.sort(key=lambda r: (-_risk_score(r), _safe_float(r.get("em"), 0.0), r.get("task_id", "")))
        selected.extend(remaining[: max_cases - len(selected)])
    selected = selected[:max_cases]
    selected.sort(key=lambda r: (_domain_of(r), -_risk_score(r), r.get("task_id", "")))
    return selected


def _summarize_feedback(feedback_history):
    if not feedback_history:
        return {"summary": "no feedback yet"}
    summary = {
        "total_entries": len(feedback_history),
        "rejected": 0,
        "invalid": 0,
        "promoted": 0,
        "reasons": [],
        "regression_ids": [],
        "domain_em_changes": {},
        "gate_reasons": [],
        "error_types": [],
    }
    for entry in feedback_history:
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        if status == "rejected":
            summary["rejected"] += 1
        elif status == "invalid":
            summary["invalid"] += 1
        elif status == "promoted":
            summary["promoted"] += 1
        error_type = entry.get("error_type")
        if error_type:
            summary["error_types"].append(error_type)
        bounded = entry.get("bounded_risk")
        if isinstance(bounded, dict):
            for reason in bounded.get("reasons", []) or []:
                summary["reasons"].append(reason)
        counterfactual = entry.get("counterfactual")
        if isinstance(counterfactual, dict):
            for task_id in counterfactual.get("all_regression_ids", []) or []:
                summary["regression_ids"].append(task_id)
            changes = counterfactual.get("domain_em_changes")
            if isinstance(changes, dict):
                for domain, change in changes.items():
                    summary["domain_em_changes"].setdefault(domain, []).append(change)
        gate = entry.get("gate")
        if isinstance(gate, list):
            for item in gate:
                if isinstance(item, dict) and item.get("reason"):
                    summary["gate_reasons"].append(item["reason"])
    summary["reasons"] = sorted(set(summary["reasons"]))
    summary["gate_reasons"] = sorted(set(summary["gate_reasons"]))
    summary["error_types"] = sorted(set(summary["error_types"]))
    summary["regression_ids"] = summary["regression_ids"][:20]
    return summary


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    feedback_summary = _summarize_feedback(feedback_history)
    instruction = (
        "You are improving a Task policy for HotpotQA, 2Wiki and GSM8K. "
        "Return ONLY one strict JSON object with exactly these keys: "
        "system_prompt (string), post_rules_code (Python string), change_reason (string), "
        "expected_improvements (list of strings), expected_invariants (list of strings). "
        "post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. "
        "No reflection, file/network/process operations. No decorators, lambdas or classes. "
        "Empty AUDIT_RULES is allowed. Preserve joint entity answers and math. "
        "Always finish with Final Answer: <answer>. "
        "Use the learning cases and feedback summary to improve reasoning, not to memorize answers. "
        "Avoid changes that caused regressions or entropy spikes in prior feedback. "
        "Prefer conservative, low-risk edits that keep or improve worst-domain EM."
    )
    user_payload = {
        "parent_policy": parent_policy,
        "learning_cases": selected_cases,
        "feedback_summary": feedback_summary,
        "feedback_history": feedback_history,
    }
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": str(user_payload)},
    ]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    repair_instruction = (
        "Repair this blocked candidate exactly once using the supplied causal evidence. "
        "Return the complete strict JSON object with the same keys as before. "
        "Remove or weaken rules implicated in regressions or entropy spikes. "
        "Do not add new risky behavior. Keep the policy conservative and preserve "
        "joint entity answers, math, and the Final Answer: <answer> format."
    )
    messages.append({
        "role": "user",
        "content": str({
            "instruction": repair_instruction,
            "candidate_policy": candidate_policy,
            "counterfactual_report": counterfactual_report,
        }),
    })
    return messages
