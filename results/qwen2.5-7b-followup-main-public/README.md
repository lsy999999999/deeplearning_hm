# Qwen2.5-7B + DeepSeek 主实验公开结果

[中文主报告](REPORT_CN.md) · [三种子逐组表格](main_results.csv) · [独立审计](independent_audit.json)

本目录发布主实验的汇总、候选摘要、用量回执、实际环境及冻结源码快照。完整题面、金答案、原始Meta请求及逐题输出按项目AGENTS要求留在本地，不包含在Git提交中；它们位于本地 `results/qwen2.5-7b-followup-main/` 与 `configs/study_v2/`。

`source_snapshot.zip` 保存开跑前54份推理源码和2份测试，避免后续仓库改动影响本次代码溯源。`pre_run_source_freeze.json` 是实际源码哈希。报告与导出脚本在实验完成后离线运行，不参与候选生成或选择。

同候选选择对比和真实固定/自改Meta对比是两种不同问题；三次搜索选中相同策略时，600题最终推理复用，不伪称三次独立生成。完整六项消融未在本次执行。

具备本地冻结清单时，可用 `scripts/materialize_followup_manifest.py` 从固定来源revision恢复输入并校验哈希；没有该私有清单时不能据公开汇总声称已独立复现所有逐题结果。
