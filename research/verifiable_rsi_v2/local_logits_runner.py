from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .schemas import RolloutRecord, TaskExample
from .scoring import score_prediction


DEFAULT_MODEL_PATHS = {
    "qwen2.5-7b": "/home/lsyedith/query-av1-4090/models/Qwen2.5-7B-Instruct",
    "llama3-8b": "/home/lsyedith/query-v1-budget-gpu2-4090/models/Meta-Llama-3-8B-Instruct",
    "qwen2.5-0.5b": "/home/lsyedith/query-v1-budget-gpu2-4090/models/Qwen2.5-0.5B-Instruct",
}


class LocalLogitsTaskRunner:
    """Zero-API local open-weight Task Agent returning exact last-layer Shannon entropies."""

    def __init__(
        self,
        model_key_or_path: str = "qwen2.5-7b",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ):
        resolved = DEFAULT_MODEL_PATHS.get(model_key_or_path.lower(), model_key_or_path)
        self.model_id = model_key_or_path
        self.model_path = str(Path(resolved))
        self.device = device
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device).eval()
        self.load_seconds = time.time() - t0

    @staticmethod
    def format_user_prompt(task: TaskExample) -> str:
        if task.context.strip():
            return f"Context:\n{task.context.strip()}\n\nQuestion:\n{task.question.strip()}"
        return f"Question:\n{task.question.strip()}"

    def _find_answer_span_start(self, gen_ids: list[int], raw_text: str) -> int:
        """Locate token start index right after 'Final Answer:' or '####' if present."""
        lower = raw_text.lower()
        marker_pos = -1
        marker_len = 0
        for marker in ("final answer:", "####"):
            pos = lower.rfind(marker)
            if pos > marker_pos:
                marker_pos = pos
                marker_len = len(marker)
        if marker_pos < 0:
            return 0
        target_char = marker_pos + marker_len
        # Incrementally decode prefix tokens to locate the exact token boundary
        for i in range(1, len(gen_ids) + 1):
            prefix = self.tokenizer.decode(gen_ids[:i], skip_special_tokens=True)
            if len(prefix) >= target_char:
                return min(i, max(0, len(gen_ids) - 1))
        return 0

    def run_task(
        self,
        task: TaskExample,
        system_prompt: str,
        policy_id: str,
        max_new_tokens: int = 64,
        keep_token_entropies: bool = False,
    ) -> RolloutRecord:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self.format_user_prompt(task)},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        t0 = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency = time.time() - t0

        gen_tensor = outputs.sequences[0][inputs["input_ids"].shape[1]:]
        gen_ids = gen_tensor.tolist()
        raw_output = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Exact full-vocab Shannon entropy H_t = -sum p_t(v) log p_t(v)
        # Exclude trailing EOS token from entropy statistics if present
        effective_len = len(outputs.scores)
        if gen_ids and self.tokenizer.eos_token_id is not None and gen_ids[-1] == self.tokenizer.eos_token_id:
            effective_len = max(1, effective_len - 1)

        entropies: list[float] = []
        for step_idx in range(effective_len):
            logits = outputs.scores[step_idx][0].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            h = -(probs * log_probs).sum().item()
            entropies.append(float(h))

        mean_h = sum(entropies) / len(entropies) if entropies else 0.0
        max_h = max(entropies) if entropies else 0.0
        first_h = entropies[0] if entropies else 0.0

        span_start = self._find_answer_span_start(gen_ids[:effective_len], raw_output)
        span_entropies = entropies[span_start:] if span_start < len(entropies) else entropies
        ans_span_h = sum(span_entropies) / len(span_entropies) if span_entropies else mean_h

        em, f1, extracted = score_prediction(task.domain, raw_output, task.gold_answer)
        return RolloutRecord(
            task_id=task.task_id,
            domain=task.domain,
            subtask=task.subtask,
            policy_id=policy_id,
            model_id=self.model_id,
            raw_output=raw_output,
            extracted_answer=extracted,
            gold_answer=task.gold_answer,
            em=em,
            f1=f1,
            mean_entropy=mean_h,
            answer_span_entropy=ans_span_h,
            max_entropy=max_h,
            first_token_entropy=first_h,
            num_tokens=len(entropies),
            latency_sec=latency,
            token_entropies=entropies if keep_token_entropies else [],
        )

    def run_batch(
        self,
        tasks: list[TaskExample],
        system_prompt: str,
        policy_id: str,
        max_new_tokens: int = 64,
        keep_token_entropies: bool = False,
    ) -> list[RolloutRecord]:
        return [
            self.run_task(
                t,
                system_prompt=system_prompt,
                policy_id=policy_id,
                max_new_tokens=max_new_tokens,
                keep_token_entropies=keep_token_entropies,
            )
            for t in tasks
        ]
