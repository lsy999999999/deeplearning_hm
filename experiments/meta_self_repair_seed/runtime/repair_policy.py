"""Executable seed policy for a compact code-repair Meta Agent.

This file is an editable part of the Meta snapshot. The external controller
owns execution, evidence labels, patch application, budgets, and adoption.
"""
import json


def select_evidence(evidence):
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
            "Return JSON {reason: string, edits: [{old: unique exact substring, new: replacement}]}."
        )
    else:
        instruction = (
            "You are the Meta Agent repairing the supplied Task Agent code. "
            "Make a minimal reusable correction based on the actual execution evidence. "
            "Preserve useful existing behavior. Do not memorize names, task IDs or answers. "
            "Keep existing imports, before_final, model requests, and function signatures unchanged. "
            "You may edit the supplied deterministic helpers and add pure helper functions. "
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
