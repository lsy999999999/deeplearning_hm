"""Meta policy that selects learning cases and builds proposal/repair messages."""

import re
import math


def select_learning_cases(train_records, max_cases=12):
    """Select a diverse set of learning cases from train_records.

    Prioritizes cases with high entropy, low EM, and domain diversity.
    """
    if not train_records:
        return []

    # Group by domain
    by_domain = {}
    for r in train_records:
        domain = r.get("domain", "unknown")
        by_domain.setdefault(domain, []).append(r)

    # Sort each domain by a heuristic: high entropy, low EM, then task_id
    for domain in by_domain:
        by_domain[domain].sort(
            key=lambda r: (
                -r.get("answer_span_entropy", 0.0),
                r.get("em", 0.0),
                r.get("task_id", ""),
            )
        )

    # Round-robin selection across domains
    selected = []
    domains = sorted(by_domain.keys())
    idx = {d: 0 for d in domains}
    while len(selected) < max_cases:
        added = False
        for d in domains:
            if idx[d] < len(by_domain[d]):
                selected.append(by_domain[d][idx[d]])
                idx[d] += 1
                added = True
                if len(selected) >= max_cases:
                    break
        if not added:
            break

    return selected


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    """Build messages for proposing a new policy."""
    instruction = (
        "You are an expert AI policy designer. Your task is to improve the Task policy for HotpotQA, 2Wiki, and GSM8K. "
        "Return ONLY one JSON object with exactly these keys: system_prompt (string), post_rules_code (Python string), "
        "change_reason (string), expected_improvements (list of strings), expected_invariants (list of strings). "
        "The post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. No reflection, file/network/process operations. "
        "No decorators, lambdas or classes. Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Use the provided learning cases and feedback history to improve reasoning rather than memorizing answers. "
        "Focus on reducing regressions and improving worst-domain performance."
    )
    user_content = {
        "parent_policy": parent_policy,
        "learning_cases": selected_cases,
        "feedback_history": feedback_history,
    }
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": str(user_content)},
    ]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    """Build messages for repairing a blocked candidate policy."""
    messages = build_proposal_messages(parent_policy, [], [])
    repair_instruction = (
        "The candidate policy was blocked. Repair it once using the supplied causal evidence. "
        "Return the complete strict JSON object with the same keys as before. "
        "Address the specific regressions and issues identified in the counterfactual report. "
        "Ensure the repaired policy does not repeat the same mistakes."
    )
    user_content = {
        "instruction": repair_instruction,
        "candidate_policy": candidate_policy,
        "counterfactual_report": counterfactual_report,
    }
    messages.append({"role": "user", "content": str(user_content)})
    return messages
