# P0 退步上限敏感性分析

[一页报告](report.pdf) · [可编辑源码](report.tex)

[汇总数据](../../../results/qwen2.5-7b-v2.2-pareto-public/pareto_summary.json)中按 gate_mode、r_max 和 method 区分设置。表格选取 worst_domain_tolerance_0.025 和 Full_RiskComposite_beta0.25。比较排序或移除约束时，逐种子对照 selected_policy_ids。[独立复算记录](../../../results/qwen2.5-7b-v2.2-pareto-public/independent_audit.json)覆盖 4200 条结果。

在本目录连续执行两次 `xelatex -halt-on-error -no-shell-escape report.tex`。已渲染检查第 1 页，共 1 页。
