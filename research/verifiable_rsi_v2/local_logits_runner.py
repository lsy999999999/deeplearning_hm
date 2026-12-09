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
        dtype: torch.dtype = torch.float16,
    ):
        resolved = DEFAULT_MODEL_PATHS.get(model_key_or_path.lower(), model_key_or_path)
        self.model_id = model_key_or_path
        self.model_path = str(Path(resolved))
        self.device = device
        # FP16 avoids BF16 activation rounding changing near-tied greedy outputs
        # across batch shapes. All reported logits entropy is still exact FP32.
        if str(device).startswith("cuda"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        stop_ids = set()
        eos = self.tokenizer.eos_token_id
        stop_ids.update(eos if isinstance(eos, list) else [eos])
        vocab = self.tokenizer.get_vocab()
        for token in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
            if token in vocab:
                stop_ids.add(vocab[token])
        self.stop_token_ids = sorted(x for x in stop_ids if x is not None and x >= 0)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            local_files_only=True,
            attn_implementation="sdpa",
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

    @staticmethod
    def effective_length(gen_ids, stop_token_ids, pad_token_id):
        stops = set(stop_token_ids) | {pad_token_id}
        return next((i for i, token in enumerate(gen_ids) if token in stops), len(gen_ids))

    @staticmethod
    def step_entropies(scores):
        # Vectorize over every row and the full vocabulary, retaining only B scalars/step.
        values = []
        for logits in scores:
            logp = torch.log_softmax(logits.float(), dim=-1)
            values.append(-torch.special.xlogy(logp.exp(), logp.exp()).sum(dim=-1))
        return torch.stack(values, dim=1).cpu().tolist() if values else []

    def run_task(self, task, system_prompt, policy_id, max_new_tokens=256,
                 keep_token_entropies=False):
        return self.run_batch([task], system_prompt, policy_id, max_new_tokens,
                              keep_token_entropies, batch_size=1)[0]

    def run_batch(self, tasks, system_prompt, policy_id, max_new_tokens=256,
                  keep_token_entropies=False, batch_size=4):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        records = []
        prompts_all = [self.tokenizer.apply_chat_template([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self.format_user_prompt(t)},
        ], tokenize=False, add_generation_prompt=True) for t in tasks]
        # Common prefill width prevents batch-size-dependent padding/attention paths.
        prompt_width = max((len(self.tokenizer.encode(p)) for p in prompts_all), default=0)
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start:start + batch_size]
            prompts = prompts_all[start:start + batch_size]
            inputs = self.tokenizer(prompts, padding="max_length", max_length=prompt_width,
                                    return_tensors="pt").to(self.device)
            prompt_len = inputs["input_ids"].shape[1]
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    return_dict_in_generate=True, output_scores=False, output_logits=True,
                    eos_token_id=self.stop_token_ids,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                # Raw logits precede repetition penalties and other generation processors.
                # The scores fallback supports the lightweight unit-test model only.
                entropy_logits = getattr(outputs, 'logits', None)
                if entropy_logits is None:
                    entropy_logits = outputs.scores
                all_entropies = self.step_entropies(entropy_logits)
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize(self.device)
            latency = time.perf_counter() - t0
            for i, task in enumerate(chunk):
                gen_ids = outputs.sequences[i][prompt_len:].tolist()
                eff_len = self.effective_length(gen_ids, self.stop_token_ids,
                                                self.tokenizer.pad_token_id)
                gen_ids = gen_ids[:eff_len]
                entropies = all_entropies[i][:eff_len] if all_entropies else []
                raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                span_start = self._find_answer_span_start(gen_ids, raw)
                span = entropies[span_start:]
                mean_h = sum(entropies) / len(entropies) if entropies else 0.0
                answer_h = sum(span) / len(span) if span else mean_h
                em, f1, extracted = score_prediction(task.domain, raw, task.gold_answer)
                records.append(RolloutRecord(
                    task_id=task.task_id, domain=task.domain, subtask=task.subtask,
                    policy_id=policy_id, model_id=self.model_id, raw_output=raw,
                    extracted_answer=extracted, gold_answer=task.gold_answer, em=em, f1=f1,
                    mean_entropy=mean_h, answer_span_entropy=answer_h,
                    max_entropy=max(entropies, default=0.0),
                    first_token_entropy=entropies[0] if entropies else 0.0,
                    num_tokens=eff_len, latency_sec=latency / len(chunk),
                    token_entropies=entropies if keep_token_entropies else [],
                    metadata={"batch_size": len(chunk), "batch_latency_sec": latency,
                              "prompt_padded_tokens": prompt_len, "padding_width_mode": "call_global",
                              "entropy_definition": "raw_last_layer_logits_v1",
                              "generated_at_limit": eff_len == max_new_tokens},
                ))
            del outputs
        return records
