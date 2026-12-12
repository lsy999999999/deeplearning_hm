"""Improved executable Meta strategy for learning-case selection, proposal and repair."""


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases that expose the most dangerous failure modes:
    # 1) high-entropy / disagreement cases (risk of silent spikes),
    # 2) low-entropy confident-wrong cases (risk of confident wrongness),
    # 3) domain coverage so no domain is ignored.
    def risk_key(r):
        em = r.get("em", 0.0)
        ent = r.get("answer_span_entropy", 0.0)
        # High entropy is risky; low entropy with wrong answer is also risky.
        # Combine into a single score: prefer high entropy, then low em.
        return (-ent, em, r.get("task_id", ""))

    ordered = sorted(train_records, key=risk_key)

    # Ensure domain diversity: pick top cases per domain first, then fill.
    domains = {}
    for r in ordered:
        d = r.get("domain", "unknown")
        domains.setdefault(d, []).append(r)

    selected = []
    seen = set()
    # Round-robin across domains to guarantee coverage.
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

    # Fill remaining slots with highest-risk cases overall.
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
        "CRITICAL: Avoid rules that change the final answer line in ways that break exact match. "
        "In particular, do NOT add rules that append or remove text after 'Final Answer:' "
        "unless they are strictly necessary and proven safe. "
        "Prefer rules that normalize whitespace, remove question echoes, or trim trailing "
        "punctuation only when it does not alter the answer content. "
        "If feedback shows regressions from a rule, do not repeat that rule. "
        "Focus on improving reasoning quality and reducing confident wrongness."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": (
            "Repair this blocked candidate once, using the supplied causal evidence. "
            "Return the complete strict JSON object. "
            "Analyze the counterfactual_report: identify which rules caused regressions "
            "and remove or fix them. Do not reintroduce rules that are implicated in "
            "regressions. If a rule restores correctness when disabled, it is harmful; "
            "remove it. If a rule has no effect, consider removing it to reduce risk. "
            "Keep the policy simple and safe. "
            "Ensure the final answer line is preserved exactly as the model produced it, "
            "unless a rule is proven to fix a specific failure without causing regressions."
        ),
        "candidate_policy": candidate_policy,
        "counterfactual_report": counterfactual_report
    })})
    return messages
