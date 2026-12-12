"""Meta strategy v2: risk-aware case selection and evidence-driven proposal/repair."""


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases that expose risk: high entropy, high answer-span entropy,
    # and disagreement-prone domains. Keep a balanced mix across domains.
    def risk_key(r):
        em = r.get("em", 0.0)
        ent = r.get("answer_span_entropy", 0.0)
        # Prefer low-EM (hard) cases with high entropy; break ties by task_id.
        return (em, -ent, r.get("task_id", ""))

    ordered = sorted(train_records, key=risk_key)

    # Balance across domains: take up to max_cases, but ensure at least one
    # from each domain if available, then fill by risk order.
    domains = {}
    for r in ordered:
        d = r.get("domain", "unknown")
        domains.setdefault(d, []).append(r)

    selected = []
    seen = set()
    # First pass: one per domain (round-robin) to avoid domain collapse.
    domain_names = sorted(domains.keys())
    idx = 0
    while len(selected) < max_cases and any(domains[d] for d in domain_names):
        d = domain_names[idx % len(domain_names)]
        if domains[d]:
            r = domains[d].pop(0)
            tid = r.get("task_id")
            if tid not in seen:
                selected.append(r)
                seen.add(tid)
        idx += 1

    # Second pass: fill remaining slots by global risk order.
    for r in ordered:
        if len(selected) >= max_cases:
            break
        tid = r.get("task_id")
        if tid not in seen:
            selected.append(r)
            seen.add(tid)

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
        "Use learning feedback to improve reasoning rather than memorizing answers. "
        "CRITICAL: Avoid post-rules that rewrite or truncate the final answer. "
        "The feedback shows that rules like ensure_final_answer, trim_final_answer, "
        "remove_duplicate_final, and remove_leading_question caused regressions by "
        "changing correct answers or introducing 'Not specified in the given context'. "
        "Prefer prompt-level improvements that strengthen reasoning and answer extraction "
        "without post-processing the final answer. "
        "If you add post-rules, they must be conservative: only normalize whitespace, "
        "strip trailing punctuation, or ensure a single 'Final Answer:' line without "
        "altering the answer content. "
        "Do not add rules that replace the answer with a fallback string. "
        "Do not add rules that remove or rewrite the final answer based on heuristics. "
        "Focus on improving the system_prompt to guide the model to: "
        "(1) extract the exact answer span from context for HotpotQA/2Wiki, "
        "(2) perform step-by-step arithmetic for GSM8K, "
        "(3) avoid hallucinating 'Not specified' when the answer is present, "
        "(4) keep answers concise and entity-focused. "
        "The feedback shows that prompt changes alone can improve EM without post-rule regressions."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    repair_instruction = (
        "Repair this blocked candidate once, using the supplied causal evidence. "
        "Return the complete strict JSON object with the same keys. "
        "The counterfactual report shows which post-rules caused regressions. "
        "If a rule is implicated in regressions (e.g., ensure_final_answer, trim_final_answer, "
        "remove_duplicate_final, remove_leading_question), remove it or make it strictly "
        "non-destructive: only normalize whitespace and ensure a single 'Final Answer:' line "
        "without changing the answer content. "
        "Do not add fallback strings like 'Not specified in the given context'. "
        "Prefer moving improvements into system_prompt instead of post-rules. "
        "Ensure the repaired candidate does not regress on the listed regression IDs. "
        "If no safe post-rule exists, return an empty AUDIT_RULES list and improve the prompt."
    )
    messages.append({"role": "user", "content": str({
        "instruction": repair_instruction,
        "candidate_policy": candidate_policy,
        "counterfactual_report": counterfactual_report})})
    return messages
