"""Meta policy v2: risk-aware learning-case selection and evidence-driven proposal/repair."""


def select_learning_cases(train_records, max_cases=12):
    # Prefer cases that are informative for risk: high entropy, high answer-span entropy,
    # and a spread across domains. Avoid over-weighting already-easy cases.
    def key(r):
        em = r.get("em", 0.0)
        ent = r.get("answer_span_entropy", 0.0)
        # prioritize uncertain cases (em near 0.5) and high entropy
        uncertainty = 1.0 - abs(em - 0.5) * 2.0
        return (-(uncertainty + ent), r.get("task_id", ""))

    ordered = sorted(train_records, key=key)

    # Ensure domain diversity: pick up to max_cases with a soft cap per domain.
    selected = []
    domain_counts = {}
    per_domain_cap = max(2, max_cases // 3)
    for r in ordered:
        dom = r.get("domain", r.get("task_id", "").split(":")[0])
        if domain_counts.get(dom, 0) >= per_domain_cap:
            continue
        selected.append(r)
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        if len(selected) >= max_cases:
            break

    # If diversity cap left us short, fill from the remaining ordered list.
    if len(selected) < max_cases:
        for r in ordered:
            if r not in selected:
                selected.append(r)
                if len(selected) >= max_cases:
                    break
    return selected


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
        "IMPORTANT: Prior candidates were rejected for regressions and entropy spikes. "
        "Prefer conservative changes that do not alter correct answers. "
        "Avoid rules that rewrite or truncate answers; prefer formatting-only rules. "
        "If feedback shows regressions on specific task_ids, do not add rules that "
        "change those answers. Keep AUDIT_RULES minimal or empty if uncertain."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    instruction = (
        "Repair this blocked candidate once, using the supplied causal evidence. "
        "Return the complete strict JSON object with the same keys. "
        "Focus on removing or weakening rules implicated in regressions. "
        "If rule_leave_one_out shows a rule does not restore correctness, "
        "consider dropping it. If no rule is implicated, prefer reverting to "
        "the parent policy's AUDIT_RULES or an empty list. "
        "Do not introduce new aggressive rewriting rules. "
        "Preserve all correct answers from the parent."
    )
    messages.append({"role": "user", "content": str({
        "instruction": instruction,
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
