"""Improved executable Meta strategy. All subsequent versions are model-authored."""


def select_learning_cases(train_records, max_cases=12):
    # Sort by a composite risk score: prioritize high entropy, low EM, and domain diversity.
    # Use a deterministic tie-breaker on task_id.
    def risk_key(r):
        # Higher entropy and lower EM indicate more uncertain/error-prone cases.
        # Also consider answer_span_entropy if present.
        entropy = r.get("answer_span_entropy", 0.0)
        em = r.get("em", 0.0)
        # Composite: high entropy, low em, and a small bonus for domain diversity (handled later).
        return (-entropy, em, r.get("task_id", ""))
    ordered = sorted(train_records, key=risk_key)
    # Ensure domain diversity: pick top cases from each domain if possible.
    domains = {}
    for r in ordered:
        d = r.get("domain", "unknown")
        domains.setdefault(d, []).append(r)
    selected = []
    # Round-robin across domains to get up to max_cases.
    domain_keys = sorted(domains.keys())
    idx = 0
    while len(selected) < max_cases and any(domains[d] for d in domain_keys):
        d = domain_keys[idx % len(domain_keys)]
        if domains[d]:
            selected.append(domains[d].pop(0))
        idx += 1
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
        "Focus on reducing regressions: avoid changing correct answers, especially for HotpotQA and 2Wiki. "
        "Prioritize cases with high entropy and low EM from the learning cases. "
        "Ensure the policy does not introduce silent entropy spikes or confident wrongness. "
        "The feedback history shows that previous attempts caused regressions on HotpotQA and 2Wiki; "
        "therefore, be conservative and only add rules that are clearly beneficial. "
        "Consider that the parent policy already performs well on GSM8K; do not degrade it. "
        "If adding rules, test them mentally against the learning cases to avoid breaking correct answers."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": "Repair this blocked candidate once, using the supplied causal evidence. "
                       "The candidate caused regressions on specific tasks; analyze the counterfactual_report "
                       "to identify which rules (if any) are implicated. If no rules are implicated, "
                       "the issue may be in the system_prompt. Return the complete strict JSON object. "
                       "Ensure the repaired policy does not repeat the same regressions. "
                       "Pay attention to tasks with high delta_entropy and pred_changed=true. "
                       "If a rule's removal restores correctness, consider removing or modifying it. "
                       "If the system_prompt caused the change, revise it to be more conservative. "
                       "The goal is to pass the bounded risk gate: reduce regressions and improve net gain.",
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
