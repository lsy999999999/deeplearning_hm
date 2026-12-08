# Verifiable RSI V2: controlled upgrade and smoke

The four implementation stages follow `docs/verifiable-rsi-v2/DESIGN_SPEC_PARTS_1_AND_2.md`.
No 1,080-question study is launched by the smoke entry point.

## Engine and gates

`LocalLogitsTaskRunner.run_batch(..., batch_size=4, max_new_tokens=256)` uses left padding,
all valid EOS/EOT tokens, and full-vocabulary FP32 Shannon entropy. Each row stops entropy
accounting at its **first** stop/pad token. The answer-span marker definition is preserved.
The default Qwen inference dtype is FP16: BF16 did not meet the requested batch equivalence
threshold on the prescribed 12 tasks. Every failed BF16 check is archived. All prompts in
one call share a common padded width to reduce batch-shape-dependent attention differences.
The dtype argument remains available for explicit BF16 experiments, which need revalidation.

`parent_weighted_dual_gate` implements the specification's exact inverse-parent-entropy
weights and three modes. Selection never reads labels. `evaluate_gate_ablation` measures
regression recall, candidate-error precision, and separately regression precision; random
sampling uses the same maximum budget and 200 seeded trials. V1 remains unchanged.

## Candidate execution and isolation

Task policies contain a prompt and an unmodified model-authored Python rules string.
`policy_sandbox.py` restricts imports, reflection, top-level execution and rule signatures;
it runs code in a separate interpreter with an empty credential environment, resource
limits, and a maximum ten-second timeout. At most four named pure rules are allowed.
Invalid syntax, execution errors and invalid JSON count as failed proposals without retries.

The offline simulator uses the **candidate's raw drafts**, then disables each rule in turn.
It attributes harm to a rule only when the intervention restores correctness on that same
draft. Prompt changes are not causally attributed by rule replay. Paired domain score drops
also veto adoption and trigger at most one directed repair. The default M adoption rule
requires zero per-item regressions and positive net gain. Rejected and repaired candidates
remain in `candidates_pool.json` with complete model JSON, rollouts and evidence.

The seed Meta strategy is executable source with learning-case selection, proposal and repair
message builders. New Meta source is generated once and checked without alteration. Old and
new Meta receive the same feedback, initial Task, distinct Meta probes, and one proposal
opportunity each. Only strictly better downstream dev results with no new train/dev-probe
regressions promote the new Meta for the next round. Shadow Tasks do not enter the main Task
selection. A one-round smoke does not measure a multi-round fixed-vs-self treatment effect.

## Zero-API checks

On the GPU machine, from `/home/lsyedith/RSI_v2`:

```bash
/home/lsyedith/rsi_v2_venv/bin/python -m pytest tests/test_verifiable_rsi_v2.py -q
HF_ENDPOINT=https://hf-mirror.com /home/lsyedith/rsi_v2_venv/bin/python -m research.verifiable_rsi_v2.prepare_smoke_inputs
CUDA_VISIBLE_DEVICES=0 /home/lsyedith/rsi_v2_venv/bin/python -m research.verifiable_rsi_v2.validate_upgrade --tasks results/verifiable-rsi-v2-smoke/batch_tasks.json
```

Preparation refuses to overwrite frozen inputs. The GPU equivalence checker benchmarks the
first twelve historical smoke IDs, excludes loading and identical short warmups from timing,
and writes both complete rollout sets. A historical gate replay needs no GPU:

```bash
python -m research.verifiable_rsi_v2.validate_upgrade --gate-only
```

## Controlled API smoke

Inject `MATPOOL_API_KEY` into the process environment only, without shell-history literals or
credential files. Use a fresh run directory; do not rerun the paid smoke to obtain a desired
result.

```bash
CUDA_VISIBLE_DEVICES=0 /home/lsyedith/rsi_v2_venv/bin/python -m research.verifiable_rsi_v2.run_qwen_rsi_study \
  --manifest-dir results/verifiable-rsi-v2-smoke/smoke_frozen_36 \
  --output results/verifiable-rsi-v2-smoke/NEW_UNIQUE_RUN --max-api-calls 6 --seed 43
```

The endpoint is `https://token.matpool.com/v1`, requested model `DeepSeek-V4-Flash`,
temperature 0, thinking disabled, max_tokens 3000, SDK retries 0. A locked durable counter
reserves an attempt **before** dispatch, including failures. Input is limited to 60,000
characters. Model name, request ID, input/output/cache tokens and latency are saved per call.
Unknown usage fields are marked explicitly. The credential is redacted from receipts and
never inherited by candidate subprocesses. The normal path needs 4 calls, or 5 with repair,
and the shared counter caps all purposes at 6.

The 36-question slice comes from dataset **train** splits, with per domain 4 Task learning,
2 Meta learning, 4 Task development and 2 Meta development examples. All six groups have the
same five named pool lists; the final list is empty. These are engineering inputs, separate
from the formal benchmark. No sealed final answers are opened. `selection.before-final.json`
is exclusively created before any use of `read_final_gold` would be permitted.

`scripts/prepare_course_benchmarks.py` is the shared offline freezing interface for a future
formal data manifest. It requires an explicit exposure ledger, exact per-domain 50/30/40/40/200
counts and nonoverlapping IDs, removes final gold from public payloads, and refuses overwrite.
The official 1,080-question manifest and full historical exposure/alias audit are not claimed
as completed by this 36-question smoke. Use an audited official manifest for formal runs.
