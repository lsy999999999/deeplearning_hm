"""Improved executable Meta strategy for learning-case selection, proposal, and repair."""


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases with high entropy, low EM, and high answer_span_entropy to target uncertain and incorrect examples.
    # Also include a few high-EM cases to preserve correct behavior.
    # Sort by a composite score: higher entropy and lower EM are more informative.
    # Use task_id for deterministic tie-breaking.
    def score(r):
        # Combine EM (lower is better for learning) and entropy (higher is better for learning).
        # Normalize roughly: EM in [0,1], entropy typically in [0, ~5].
        # We want to select cases where the model is uncertain (high entropy) and wrong (low EM).
        # Also consider answer_span_entropy as a measure of uncertainty in the answer span.
        return (r["em"] * 2.0) - (r["answer_span_entropy"] * 1.5) - (r.get("entropy", 0.0) * 0.5)
    ordered = sorted(train_records, key=lambda r: (score(r), r["task_id"]))
    # Ensure we include some high-EM cases to avoid overfitting to failures.
    # Take top max_cases//2 from the sorted list (most informative) and fill the rest with high-EM cases.
    n_high_em = max_cases // 3
    high_em = sorted(train_records, key=lambda r: (-r["em"], r["task_id"]))[:n_high_em]
    selected = ordered[:max_cases - n_high_em]
    # Avoid duplicates
    selected_ids = set(r["task_id"] for r in selected)
    for r in high_em:
        if r["task_id"] not in selected_ids:
            selected.append(r)
            selected_ids.add(r["task_id"])
        if len(selected) >= max_cases:
            break
    return selected[:max_cases]


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    instruction = (
        "You are improving a Task policy for HotpotQA, 2Wiki and GSM8K. "
        "Return ONLY one JSON object with exactly these keys: "
        "system_prompt (string), post_rules_code (Python string), change_reason (string), "
        "expected_improvements (list of strings), expected_invariants (list of strings). "
        "post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. "
        "No reflection, file/network/process operations. No decorators, lambdas or classes. "
        "Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Use the provided learning cases and feedback history to improve reasoning, not to memorize answers. "
        "Focus on reducing regressions and entropy spikes, especially on GSM8K where the parent policy is strong. "
        "Avoid rules that change correct answers or introduce high entropy. "
        "If feedback shows regressions, propose changes that are conservative and targeted. "
        "The system_prompt should guide the model to produce concise, correct final answers. "
        "The post_rules_code should only include rules that are safe and do not alter correct outputs. "
        "Consider that the parent policy already performs well on GSM8K; do not degrade it. "
        "For HotpotQA and 2Wiki, focus on improving entity extraction and multi-hop reasoning. "
        "Use the feedback history to identify which rules caused regressions and avoid them. "
        "If no safe improvement is possible, return the parent policy unchanged with a clear reason. "
        "Ensure the JSON is valid and contains no extra text."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    repair_instruction = (
        "The candidate policy was blocked by the safety gate. "
        "Repair it once using the supplied causal evidence. "
        "Return the complete strict JSON object with the same keys as before. "
        "Focus on removing or modifying rules that caused regressions, especially on GSM8K. "
        "If the counterfactual report shows domain_em_changes with negative values, revert those changes. "
        "If the candidate introduced high entropy or confident wrongness, simplify the rules. "
        "If no safe repair is possible, return the parent policy unchanged. "
        "Ensure the repaired policy does not degrade any domain and reduces regressions. "
        "Use the rule_leave_one_out evidence to identify which rules are harmful. "
        "If a rule's removal restores correctness, consider removing it. "
        "If a rule is not implicated in any regression, it may be safe to keep. "
        "The repaired policy must still export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. "
        "No reflection, file/network/process operations. No decorators, lambdas or classes. "
        "Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Return ONLY the JSON object, no extra text."
    )
    messages.append({"role": "user", "content": str({
        "instruction": repair_instruction,
        "candidate_policy": candidate_policy,
        "counterfactual_report": counterfactual_report})})
    return messages
