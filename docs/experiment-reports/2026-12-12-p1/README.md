# P1 机制消融

[报告](report.pdf) · [源码](report.tex) · [公开证据](../../../results/qwen2.5-7b-v2.2-hard-mechanism-public/)

主表取自 summary.json，差值区间取自 family_cluster_bootstrap.json。逐次指标见 unit_metrics.json，独立复算见 independent_audit.json。自然案例取自 natural/summary.json。构造记录见 construction_validation.json。

在此目录执行两次 `xelatex -no-shell-escape -halt-on-error report.tex`。两页均已渲染检查。
