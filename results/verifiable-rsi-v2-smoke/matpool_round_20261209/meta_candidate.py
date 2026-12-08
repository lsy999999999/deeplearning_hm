"""Executable Meta strategy v2. Selects learning cases and builds proposal/repair messages."""


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases with high entropy, low EM, and high answer span entropy.
    # Also include some high-EM cases to preserve good behavior.
    ordered = sorted(train_records, key=lambda r: (-r["answer_span_entropy"], r["em"], r["task_id"]))
    return ordered[:max_cases]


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
        "Avoid post-rules that truncate or alter the final answer content; only format if necessary. "
        "Ensure math reasoning is not cut off and final answers are complete."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": "Repair this blocked candidate once, using the supplied causal evidence. Return the complete strict JSON object. Focus on fixing the specific regressions identified in the counterfactual report.",
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
