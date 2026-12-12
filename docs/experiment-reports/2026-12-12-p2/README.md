# 长轮次演化实验

[主实验报告](report.pdf) · [LaTeX](report.tex) · [P1 消融](../2026-12-12-p1/report.pdf) · [P0 风险分析](../2026-12-12-p0/report.pdf)

[公开结果](../../../results/qwen2.5-7b-v2.2-long-evolution-public/)中的 summary.json 提供逐种子分数、均值、样本标准差和成本。independent_audit.json 记录独立复算范围。task_decisions.json 和 evolution_trajectory.json 记录任务候选与分支选择。meta_trajectory.json 与 meta_sources/ 保留九次提议及其相对父策略的源码差异，含无效候选，均未晋级。候选文件仅供审阅。

在有私有记录的项目根目录运行 `.venv-study/bin/python scripts/report_v22_long_evolution.py` 复算。进入本报告目录，连续运行两次 `xelatex -no-shell-escape -halt-on-error report.tex`。两页均已渲染检查。
