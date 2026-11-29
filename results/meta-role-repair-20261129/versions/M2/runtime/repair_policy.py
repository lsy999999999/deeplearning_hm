"""Executable seed policy for a compact code-repair Meta Agent.

This file is an editable part of the Meta snapshot. The external controller
owns execution, evidence labels, patch application, budgets, and adoption.
"""
import json


def _score_case(case):
    """Rank evidence cases by how much repair signal they carry."""
    score = 0
    observed = case.get("observed") or {}
    if not observed.get("valid", True):
        score += 100
    em = observed.get("exact_match")
    f1 = observed.get("f1")
    if isinstance(em, (int, float)) and em < 1.0:
        score += 40
    if isinstance(f1, (int, float)) and f1 < 1.0:
        score += 20
    # Partial-credit cases (some overlap but not exact) are the most
    # informative for selection/truncation bugs: the answer is close but
    # wrong in shape (too short, too long, or wrong conjunct).
    if isinstance(f1, (int, float)) and 0.0 < f1 < 1.0:
        score += 25
    # Detect the singular-vs-multi-person selection failure: the draft
    # lists multiple names but the expected answer is a single name, or
    # the draft is a single name but the expected answer lists several.
    draft = case.get("draft") or ""
    expected = case.get("expected") or ""
    if isinstance(draft, str) and isinstance(expected, str):
        draft_multi = " and " in draft
        expected_multi = " and " in expected
        if draft_multi != expected_multi:
            score += 30
        # Truncation: expected is a strict prefix of the draft or vice versa.
        if draft and expected and draft != expected:
            if expected.startswith(draft) or draft.startswith(expected):
                score += 15
    prov = case.get("provenance") or ""
    if "function_boundary" in prov:
        score += 15
    if "paraphrase" in prov or "paraphrase" in (case.get("case_id") or ""):
        score += 10
    return score


def select_evidence(evidence):
    """Return evidence ordered so the most actionable cases come first.

    Keeps every case (no hidden filtering) but sorts by repair signal so the
    model attends to failures, regressions, and boundary cases before passes.
    """
    if not isinstance(evidence, list):
        return evidence
    try:
        return sorted(evidence, key=_score_case, reverse=True)
    except Exception:
        return evidence


def build_messages(mode, target_source, evidence, feedback):
    if mode == "self":
        instruction = (
            "You are the Meta Agent revising YOUR OWN executable repair policy. "
            "The target source is your runtime/repair_policy.py, not Task code. "
            "Use your actual previous patch and its execution feedback to improve "
            "how you inspect evidence and propose reusable Task repairs. "
            "Preserve select_evidence(evidence) and build_messages(mode, target_source, evidence, feedback). "
            "The latter must return system/user chat messages for both self and task modes. "
            "Only json may be imported. No I/O, external calls, code execution, or hidden data access. "
            "Change executable strategy code as needed, not just the explanation. "
            "Edits must anchor on exact substrings that exist in target_source; "
            "verify each 'old' value is a unique substring of the provided source. "
            "Do not propose Task-code regex edits in self mode. "
            "Return JSON {reason: string, edits: [{old: unique exact substring, new: replacement}]}."
        )
    else:
        instruction = (
            "You are the Meta Agent repairing the supplied Task Agent code. "
            "Make a minimal reusable correction based on the actual execution evidence. "
            "Preserve useful existing behavior. Do not memorize names, task IDs or answers. "
            "Keep existing imports, before_final, model requests, and function signatures unchanged. "
            "You may edit the supplied deterministic helpers and add pure helper functions. "
            "Diagnose the failure class before editing: "
            "(a) narrow detection regexes that miss paraphrased phrasing; "
            "(b) over-broad detection that truncates or over-selects answers; "
            "(c) inherited/imported names wrongly flagged as newly introduced (do not 'fix' by "
            "redefining inherited builtins like getattr; instead avoid introducing new references); "
            "(d) answer-formatting/truncation bugs; "
            "(e) singular-vs-multi-person selection: a 'who <role-verb>' question whose draft "
            "lists two names joined by 'and' must return the single name tied to the asked role "
            "(e.g. the director), not merely the first-listed name; conversely a plural 'who make "
            "up the cast' question must keep both names. Position-based selection is unreliable; "
            "prefer selecting the conjunct that co-occurs with the role verb in the context. "
            "Prefer broadening or narrowing a single well-scoped predicate over rewriting logic. "
            "Each 'old' value must be a unique exact substring of target_source; if unsure, "
            "choose a longer anchor. "
            "Return JSON {reason: string, edits: [{old: unique exact substring, new: replacement}]}. "
            "The program will apply your exact edits and execute the result."
        )
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps({
            "target_source": target_source,
            "evidence": select_evidence(evidence),
            "feedback": feedback,
        }, ensure_ascii=False)},
    ]
