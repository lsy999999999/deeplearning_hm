"""Single-turn Matpool client with durable, shared, pre-dispatch attempt accounting."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time


class BudgetExceededError(RuntimeError):
    pass


class MetaResponseError(ValueError):
    pass


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def strict_object(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise MetaResponseError("Duplicate JSON key")
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(MetaResponseError("Nonfinite JSON")))
    except (ValueError, TypeError) as exc:
        raise MetaResponseError("Invalid strict JSON response") from exc
    if not isinstance(value, dict):
        raise MetaResponseError("Expected JSON object")
    return value


class MatpoolMetaClient:
    base_url = "https://token.matpool.com/v1"
    model = "DeepSeek-V4.1-Flash"

    def __init__(self, output_dir, max_api_calls=6, transport=None, *, main_study=False,
                 max_tokens=3000):
        if not isinstance(max_api_calls, int) or not 0 <= max_api_calls <= (45 if main_study else 6):
            raise ValueError("API cap exceeds the declared smoke/main study budget")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_api_calls = max_api_calls
        self.transport = transport  # Dependency injection for zero-API tests only.
        self.max_tokens = max_tokens
        self.lock = threading.Lock()
        self.secret = os.environ.get("MATPOOL_API_KEY", "")
        if transport is None:
            if not self.secret:
                raise ValueError("MATPOOL_API_KEY is required in process environment")
            from openai import OpenAI
            self.sdk = OpenAI(api_key=self.secret, base_url=self.base_url, max_retries=0, timeout=180)

    def sanitize(self, obj):
        if isinstance(obj, str):
            return obj.replace(self.secret, "[REDACTED]") if self.secret else obj
        if isinstance(obj, dict):
            return {k: "[REDACTED]" if k.lower() in {"authorization", "api_key", "matpool_api_key"}
                    else self.sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (tuple, list)):
            return [self.sanitize(v) for v in obj]
        return obj

    def reserve(self, purpose):
        with self.lock, (self.output_dir / "budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.output_dir / "api_budget.json"
            state = json.loads(path.read_text()) if path.exists() else {"attempts": [], "max_api_calls": self.max_api_calls}
            cap = min(self.max_api_calls, state["max_api_calls"])
            if len(state["attempts"]) >= cap:
                raise BudgetExceededError("API attempt cap reached; no request sent")
            idx = len(state["attempts"]) + 1
            state["attempts"].append({"call_id": idx, "purpose": purpose, "reserved_unix": time.time()})
            write_json(path, state)
            return idx

    def request(self, messages, purpose):
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or set(m) != {"role", "content"}
            or m["role"] not in {"system", "user", "assistant"} or not isinstance(m["content"], str)
            for m in messages
        ):
            raise MetaResponseError("Invalid messages")
        if len(json.dumps(messages, ensure_ascii=False)) > getattr(self, 'input_char_limit', 60000):
            raise MetaResponseError("Input exceeds the declared character budget; no request sent")
        request = {"model": self.model, "messages": messages, "temperature": getattr(self, 'temperature', 0),
                   "max_tokens": self.max_tokens, "extra_body": {"thinking": {"type": "disabled"}}}
        idx = self.reserve(purpose)
        folder = self.output_dir / f"call_{idx:02d}_{purpose}"
        write_json(folder / "request_sanitized.json", self.sanitize({
            **request, "base_url": self.base_url, "max_retries": 0}))
        start = time.perf_counter()
        receipt = {"call_id": idx, "purpose": purpose, "requested_model": self.model,
                   "response_model": None, "prompt_tokens": None, "completion_tokens": None,
                   "cached_tokens": None, "status": "transport_error", "request_attempted": True}
        try:
            if self.transport:
                response = self.transport(request)
            else:
                response = self.sdk.chat.completions.create(**request).model_dump()
            write_json(folder / "response_raw.json", self.sanitize(response))
            usage = response.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            receipt.update(response_model=response.get("model"), response_id=response.get("id"),
                           prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                           cached_tokens=details.get("cached_tokens", usage.get("prompt_cache_hit_tokens")),
                           status="response_received")
            choice = response["choices"][0]
            receipt["finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") != "stop":
                raise MetaResponseError("Noncomplete response; candidate invalid, no retry")
            content = choice["message"].get("content")
            if not isinstance(content, str) or not content:
                raise MetaResponseError("Empty model response")
            result = strict_object(content)
            receipt["status"] = "valid_json"
            receipt["content_sha256"] = hashlib.sha256(content.encode()).hexdigest()
            return result
        except Exception as exc:
            receipt["error_type"] = type(exc).__name__
            # Never persist provider exception strings (can contain headers/request text).
            if not (folder / "response_raw.json").exists():
                write_json(folder / "response_raw.json", {"error_type": type(exc).__name__})
            if isinstance(exc, MetaResponseError):
                raise
            raise MetaResponseError("Request failed; attempt retained; no retry") from None
        finally:
            receipt["api_latency_sec"] = time.perf_counter() - start
            write_json(folder / "usage_receipt.json", self.sanitize(receipt))
            self.write_usage_summary()

    def write_usage_summary(self):
        with self.lock, (self.output_dir / "budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._write_usage_summary_locked()

    def _write_usage_summary_locked(self):
        receipts = [json.loads(p.read_text()) for p in sorted(self.output_dir.glob("call_*/usage_receipt.json"))]
        budget = json.loads((self.output_dir / "api_budget.json").read_text()) if (self.output_dir / "api_budget.json").exists() else {"attempts": []}
        result = {"actual_api_calls": len(budget["attempts"]), "max_api_calls": self.max_api_calls,
                  "receipts": receipts, "missing_receipts": len(budget["attempts"]) - len(receipts)}
        for field in ("prompt_tokens", "completion_tokens", "cached_tokens", "api_latency_sec"):
            values = [r[field] for r in receipts if r.get(field) is not None]
            result[field] = sum(values)
            result[field + "_unknown_calls"] = len(budget["attempts"]) - len(values)
        write_json(self.output_dir / "usage_receipt.json", result)
        return result
