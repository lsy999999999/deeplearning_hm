# E0后续六项消融

[中文报告](REPORT_CN.md) · [同日志报告](log_replay/REPORT_CN.md) · [机制独立审计](mechanism/independent_audit.json) · [用量回执](mechanism/usage_receipts.json)

图：[门控召回](figures/A2_gate_recall.pdf)、[反事实与轨迹](figures/A3_A4_mechanism.pdf)、[去逐题门槛](figures/A6_bad_acceptance.pdf)。表格：[LaTeX](mechanism/table.tex)。

A1/A2/A5/A6复用主实验开发日志；A3/A4在构造固定草稿上独立生成。480次新增Meta请求，无新增Qwen推理。Full与去反事实持平；Full与去轨迹的隐藏总体准确率差区间包含零，不能声称显著优势。

公开目录只含聚合指标、结构化用量、协议和审计。完整题面、金答案、原始请求与模型补丁按AGENTS保留本地私有目录。代码与复现说明见 docs/verifiable-rsi-v2/FOLLOWUP_ABLATIONS_20261209.md。
