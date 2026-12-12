"""Improved executable Meta strategy. All subsequent versions are model-authored."""


def select_learning_cases(train_records, max_cases=12):
    # Prioritize cases that are likely to expose weaknesses: high entropy, low EM, and domain diversity.
    # Also include some cases where the parent policy is confident but wrong (low entropy, low EM).
    # Sort by a composite score: higher entropy and lower EM first, then by domain to ensure diversity.
    # We'll use a simple heuristic: sort by (em, -entropy, domain) but also ensure we have at least one from each domain.
    # Since we don't have domain labels directly, we can infer from task_id prefix (e.g., 'gsm8k', 'hotpotqa', 'twowiki').
    # We'll group by domain and select top cases from each, then fill remaining slots with overall top cases.
    # This is a pure function with no external dependencies.
    
    # Helper to extract domain from task_id (assuming format like 'domain:...')
    def get_domain(record):
        tid = record.get("task_id", "")
        if ":" in tid:
            return tid.split(":")[0]
        return "unknown"
    
    # Group records by domain
    domains = {}
    for r in train_records:
        d = get_domain(r)
        if d not in domains:
            domains[d] = []
        domains[d].append(r)
    
    # Sort each domain's records by (em ascending, entropy descending) to prioritize hard cases
    for d in domains:
        domains[d].sort(key=lambda r: (r.get("em", 0.0), -r.get("answer_span_entropy", 0.0), r.get("task_id", "")))
    
    # Determine how many to take from each domain: at least 1, up to max_cases // number_of_domains, but ensure we don't exceed max_cases
    num_domains = len(domains)
    if num_domains == 0:
        return []
    
    # Base allocation: distribute evenly, but give extra to domains with more records
    base = max_cases // num_domains
    remainder = max_cases % num_domains
    
    selected = []
    # First, take base from each domain
    for d in sorted(domains.keys()):  # sort for determinism
        take = min(base, len(domains[d]))
        selected.extend(domains[d][:take])
        domains[d] = domains[d][take:]  # remove taken
    
    # Distribute remainder to domains with remaining records, round-robin
    d_list = sorted(domains.keys())
    idx = 0
    while remainder > 0 and any(domains[d] for d in d_list):
        d = d_list[idx % len(d_list)]
        if domains[d]:
            selected.append(domains[d].pop(0))
            remainder -= 1
        idx += 1
    
    # If we still have space (because some domains had fewer records), fill with remaining records from all domains
    if len(selected) < max_cases:
        remaining = []
        for d in d_list:
            remaining.extend(domains[d])
        # Sort remaining by (em ascending, entropy descending)
        remaining.sort(key=lambda r: (r.get("em", 0.0), -r.get("answer_span_entropy", 0.0), r.get("task_id", "")))
        selected.extend(remaining[:max_cases - len(selected)])
    
    # Ensure we don't exceed max_cases and return
    return selected[:max_cases]


def build_proposal_messages(parent_policy, selected_cases, feedback_history):
    instruction = (
        "You are improving a Task policy for HotpotQA, 2Wiki and GSM8K. "
        "Return ONLY one JSON object with exactly these keys: "
        "system_prompt (string), post_rules_code (Python string), change_reason (string), "
        "expected_improvements (list of strings), expected_invariants (list of strings). "
        "post_rules_code must export AUDIT_RULES as a list of up to 4 (name, function) tuples. "
        "Each named function takes (answer: str, question: str, context: str) and returns str. "
        "Only pure string operations and re/string/math imports are supported. No reflection, "
        "file/network/process operations. No decorators, lambdas or classes. Empty AUDIT_RULES is allowed. "
        "Preserve joint entity answers and math; finish with Final Answer: <answer>. "
        "Use learning feedback to improve reasoning rather than memorizing answers. "
        "Focus on reducing confident wrongness and silent entropy spikes. "
        "The parent policy is provided for reference; you may modify it. "
        "The learning cases are selected to expose weaknesses; use them to diagnose issues. "
        "The feedback history contains past attempts and their outcomes; avoid repeating mistakes."
    )
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": str({"parent_policy": parent_policy,
                                              "learning_cases": selected_cases,
                                              "feedback_history": feedback_history})}]


def build_repair_messages(parent_policy, candidate_policy, counterfactual_report):
    messages = build_proposal_messages(parent_policy, [], [])
    messages.append({"role": "user", "content": str({
        "instruction": "Repair this blocked candidate once, using the supplied causal evidence. "
                       "Return the complete strict JSON object. "
                       "Focus on fixing the specific regressions identified in the counterfactual report. "
                       "If a rule caused a regression, consider removing or modifying it. "
                       "Ensure the repaired policy does not reintroduce the same failures.",
        "candidate_policy": candidate_policy, "counterfactual_report": counterfactual_report})})
    return messages
