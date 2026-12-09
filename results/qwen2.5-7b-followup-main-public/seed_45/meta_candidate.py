"""Improved executable Meta strategy for HotpotQA, 2Wiki, GSM8K."""

import re
import string
import math


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases with low EM, high entropy, and diverse task types.
    # Also include some high-EM cases to preserve strengths.
    ordered = sorted(train_records, key=lambda r: (r["em"], -r["answer_span_entropy"], r["task_id"]))
    # Take up to max_cases, but ensure at least one from each task if possible.
    selected = []
    seen_tasks = set()
    for r in ordered:
        if len(selected) >= max_cases:
            break
        task = r.get("task_id", "").split(":")[0] if ":" in r.get("task_id", "") else "unknown"
        if task not in seen_tasks or len(selected) < max_cases // 2:
            selected.append(r)
            seen_tasks.add(task)
    # Fill remaining with next best if not enough
    for r in ordered:
        if len(selected) >= max_cases:
            break
        if r not in selected:
            selected.append(r)
    return selected[:max_cases]


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    instruction = (
        "Improve the Task policy for HotpotQA, 2Wiki and GSM8K. Return ONLY one JSON object "
        "with exactly system_prompt (string), post_rules_code (Python string), change_reason (string), "
        "expected_improvements (list of strings), expected_invariants (list of strings). "
        "post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. No reflection, "
        "file/network/process operations. No decorators, lambdas or classes. Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Use learning feedback to improve reasoning rather than memorizing answers. "
        "Focus on reducing confident wrongness and entropy spikes, especially on 2Wiki and HotpotQA. "
        "Ensure the system prompt encourages step-by-step reasoning and verification before final answer."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": "Repair this blocked candidate once, using the supplied causal evidence. Return the complete strict JSON object. "
                       "Address the specific regressions and entropy issues identified in the counterfactual report. "
                       "Maintain the AUDIT_RULES contract and pure string operations.",
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
