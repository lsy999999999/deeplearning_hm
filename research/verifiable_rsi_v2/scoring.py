from __future__ import annotations

import re
import string
from collections import Counter


def normalize_qa_answer(text: str) -> str:
    """Official HotpotQA / SQuAD-style answer normalization."""
    if not text:
        return ""
    s = text.strip()
    if "final answer:" in s.lower():
        idx = s.lower().rfind("final answer:")
        s = s[idx + len("final answer:"):].strip()
    s = s.splitlines()[0].strip() if s.splitlines() else ""
    s = s.lower()
    # remove punctuation
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    # remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # collapse whitespace
    s = " ".join(s.split())
    return s


def qa_em_f1(prediction: str, ground_truth: str) -> tuple[float, float]:
    pred_norm = normalize_qa_answer(prediction)
    gold_norm = normalize_qa_answer(ground_truth)
    if pred_norm in {"yes", "no", "noanswer"} and pred_norm != gold_norm:
        return 0.0, 0.0
    if gold_norm in {"yes", "no", "noanswer"} and pred_norm != gold_norm:
        return 0.0, 0.0
    em = 1.0 if pred_norm == gold_norm else 0.0
    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return em, f1


def extract_gsm8k_number(text: str) -> str:
    """Extract canonical numeric answer from GSM8K prediction or gold string."""
    if not text:
        return ""
    s = text.strip()
    if "####" in s:
        s = s.split("####")[-1].strip()
    elif "final answer:" in s.lower():
        idx = s.lower().rfind("final answer:")
        s = s[idx + len("final answer:"):].strip()
    # Strip commas inside numbers and currency symbols
    cleaned = s.replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not matches:
        return ""
    val = matches[-1]
    # Normalize trailing .0 or .00
    try:
        f = float(val)
        if f.is_integer():
            return str(int(f))
        return str(f)
    except ValueError:
        return val


def gsm8k_em_f1(prediction: str, ground_truth: str) -> tuple[float, float]:
    p = extract_gsm8k_number(prediction)
    g = extract_gsm8k_number(ground_truth)
    em = 1.0 if (p != "" and p == g) else 0.0
    return em, em


def score_prediction(domain: str, prediction: str, ground_truth: str) -> tuple[float, float, str]:
    d = domain.lower()
    if d == "gsm8k":
        em, f1 = gsm8k_em_f1(prediction, ground_truth)
        return em, f1, extract_gsm8k_number(prediction)
    em, f1 = qa_em_f1(prediction, ground_truth)
    return em, f1, normalize_qa_answer(prediction)
