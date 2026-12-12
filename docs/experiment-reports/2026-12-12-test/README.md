# 机制实验复测

[一页报告](report.pdf) · [LaTeX](report.tex) · [原始汇总](../../../results/qwen2.5-7b-v2.2-hard-mechanism-public/)

测试代码提交 914e149。依据 [消融复现说明](../../verifiable-rsi-v2/FOLLOWUP_ABLATIONS_20261209.md) 和 [升级规格](../../verifiable-rsi-v2/DESIGN_SPEC_V2_2_UPGRADE.md)，在有冻结输入和原始日志的项目根目录运行。

```sh
.venv-study/bin/python -m pytest -q tests/test_followup_ablations.py tests/test_followup_main.py tests/test_verifiable_rsi_v2.py tests/test_v22_pareto.py tests/test_v22_hard_mechanism.py
.venv-study/bin/python -m research.mechanism_suite_v2_hard.validate_hard_suite --suite results/qwen2.5-7b-v2.2-hard-mechanism-private/suite.json --receipt-root results/qwen2.5-7b-v2.2-hard-mechanism-private --exclusions results/qwen2.5-7b-v2.2-hard-mechanism-private/data/final_exclusions.json --output .runtime/v22-revalidation.json
.venv-study/bin/python scripts/report_v22_hard_mechanism.py --output .runtime/v22-reaudit
```

49 passed in 10.57s。验收返回 passed=true、units=40、unique_tasks=160。逐单元检查结果与原始验收一致。独立复算报告中 unit_runs_rescored=216、hidden_scores_rescored=2160。将 .runtime/v22-reaudit 下的 summary.json、unit_metrics.json、family_cluster_bootstrap.json、independent_audit.json 和 mechanism_table.tex 与原始汇总中同名文件逐字节比较，5/5 一致。复算报告中的 528 次请求是原实验开发与留出调用合计。

在报告目录运行两遍 `xelatex -no-shell-escape -halt-on-error report.tex`。已渲染并检查第1页，共1页。
