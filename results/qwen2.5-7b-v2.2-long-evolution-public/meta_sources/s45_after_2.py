"""Meta policy that selects learning cases and builds proposal/repair messages."""

import re
import math


def select_learning_cases(train_records, max_cases=12):
    """Select up to max_cases training records for learning.

    Prioritize records with high entropy (uncertainty) and low EM (errors),
    and include a mix of domains to avoid overfitting to one domain.
    """
    if not train_records:
        return []

    # Group by domain (assume domain is in 'domain' field or infer from task_id)
    domains = {}
    for r in train_records:
        domain = r.get('domain', 'unknown')
        if domain not in domains:
            domains[domain] = []
        domains[domain].append(r)

    # For each domain, sort by (em ascending, entropy descending, task_id)
    selected = []
    for domain, records in domains.items():
        # Sort: low EM first, then high entropy, then task_id for stability
        sorted_records = sorted(records, key=lambda r: (r.get('em', 0.0), -r.get('answer_span_entropy', 0.0), r.get('task_id', '')))
        # Take up to max_cases // number_of_domains, but at least 1
        per_domain = max(1, max_cases // len(domains))
        selected.extend(sorted_records[:per_domain])

    # If we have fewer than max_cases, fill with remaining records from all domains
    if len(selected) < max_cases:
        remaining = [r for r in train_records if r not in selected]
        remaining_sorted = sorted(remaining, key=lambda r: (r.get('em', 0.0), -r.get('answer_span_entropy', 0.0), r.get('task_id', '')))
        selected.extend(remaining_sorted[:max_cases - len(selected)])

    # If we have more than max_cases, trim to max_cases
    if len(selected) > max_cases:
        selected = selected[:max_cases]

    return selected


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    """Build messages for proposing a new policy."""
    instruction = (
        "You are an expert AI policy designer. Your task is to improve the Task policy for HotpotQA, 2Wiki and GSM8K. "
        "Return ONLY one JSON object with exactly these keys: system_prompt (string), post_rules_code (Python string), "
        "change_reason (string), expected_improvements (list of strings), expected_invariants (list of strings). "
        "post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. No reflection, file/network/process operations. "
        "No decorators, lambdas or classes. Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Use learning feedback to improve reasoning rather than memorizing answers. "
        "Focus on reducing regressions and improving worst-domain performance. "
        "Avoid rules that cause large entropy spikes or confident wrongness. "
        "Consider the feedback history: previous attempts were rejected due to regression_limit, nonpositive_net_gain, and worst_domain_drop. "
        "Aim for a policy that improves all domains, especially the weakest (gsm8k in some cases, twowiki in others). "
        "Ensure the policy is robust and does not degrade performance on any domain."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    """Build messages for repairing a blocked candidate policy."""
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": "Repair this blocked candidate once, using the supplied causal evidence. "
                       "Return the complete strict JSON object. "
                       "Analyze the counterfactual report: identify which rules caused regressions and remove or modify them. "
                       "Focus on reducing regressions and improving worst-domain performance. "
                       "Ensure the repaired policy does not degrade any domain and improves overall performance. "
                       "Avoid rules that cause large entropy spikes or confident wrongness.",
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
