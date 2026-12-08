# Verifiable RSI V2: exploratory implementation

This package preserves the initial Gemini implementation of local-model entropy measurement, multi-task aggregation, risk-based task selection, and counterfactual replay of answer post-processing rules.

## Contents

- `local_logits_runner.py`: local Transformers runner reporting full-vocabulary token entropy and answer-span entropy.
- `aggregators.py`: mean-score, mean-entropy, upper-tail, mean-plus-standard-deviation, and worst-domain summaries; risk-based selection and random-sampling comparison.
- `offline_replay.py`: leave-one-rule-out replay on frozen parent answers, evaluated against reference answers.
- `schemas.py` and `scoring.py`: records and QA/math answer scoring.
- `smoke_study.py`: four manually specified prompts on development slices of HotpotQA, 2WikiMultiHopQA, and GSM8K.
- `plot_smoke.py`: plot the saved smoke-study outputs.
- `probes/entropy_probe.py`: original ten-question, three-prompt diagnostic probe.
- `tests/test_verifiable_rsi_v2.py`: CPU tests in the repository test directory.
- `results/verifiable-rsi-v2-smoke/`: saved exploratory rollouts, summaries, and figure.

## Run

From the repository root, run the existing CPU tests:

```sh
python -m pytest -q tests/test_verifiable_rsi_v2.py
```

The GPU smoke study requires PyTorch, Transformers, datasets, a CUDA device, and local model files. Default model locations are in `local_logits_runner.py` and reflect the original development server. Set up the model location before running:

```sh
python -m research.verifiable_rsi_v2.smoke_study
python -m research.verifiable_rsi_v2.plot_smoke
```

The original diagnostic probe also contains its original local model path. Smoke scripts write to `results/verifiable-rsi-v2-smoke/`; use a separate checkout or preserve existing outputs before rerunning.

## Interpretation

These files are exploratory components and saved smoke-study results. The prompt variants are manually specified, and the smoke loader reads public dataset slices, including GSM8K test examples used here for development. These examples must be excluded from future independent evaluation.

Rule replay applies post-processing functions to frozen parent answers and uses gold answers for correctness checks. It does not simulate arbitrary changes to prompts, reasoning, or tool use. The smoke runner generates new model outputs to obtain candidate entropy; that inference cost remains part of evaluation cost.

The package does not yet implement an integrated Meta proposal/repair/self-modification loop. The saved experiments do not establish an end-to-end RSI improvement, predictive early warning, or a general cost/generalization advantage.
