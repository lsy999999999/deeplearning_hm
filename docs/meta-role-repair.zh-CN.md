# 角色错误：Meta自修与固定Meta对照复核

本轮已执行，见[报告](../results/meta-role-repair-20261129/REPORT_CN.md)和[机器修改日志](../results/meta-role-repair-20261129/RSI_ITERATIONS.md)。默认Agent未替换。候选源码在结果目录`versions/{M2,fixed-M1,recursive-M2}/`。

## 零API复核

在仓库根目录运行，输出必须使用未存在的新路径：

```bash
.venv/bin/python -B scripts/run_meta_role_repair.py audit --run results/meta-role-repair-20261129 --output /tmp/meta-role-core-audit.json
.venv/bin/python -B scripts/audit_meta_role_evidence.py --run results/meta-role-repair-20261129 --output /tmp/meta-role-evidence-audit.json
.venv/bin/python -m pytest tests/test_meta_role_repair.py tests/test_meta_self_repair.py tests/test_evidence_selection.py tests/test_conservative_repair.py tests/test_upstream_diagnosis.py FlashRSI/tests/test_rule_integration.py FlashRSI/tests/test_diagnosis_guards.py -q
```

核心审计重建策略实际构造的请求、模型回复、源码、diff、Snapshot与6份评估。证据审计另检查旧演示/历史文件，并对32条新人工用例记录实际helper调用与返回。两项均不请求模型。

## 未来新一轮运行

保留已执行驱动和冻结目录。新建驱动与目录，从保存的父Snapshot开始；将本轮已公开的最终检查标记为学习。开跑前冻结未见实体和更复杂的关系句。先运行Meta self模式生成新策略，再加载新策略生成Task补丁，控制器应用精确原回复并执行。固定Meta对照使用同起点、相同学习反馈和相同Task修改机会，额外自改费用单列。

Meta反馈应包含实际函数路径：误选另一电影角色、角色未知时first_name回退、同句不同角色误判共享。由Meta提出并编写修正，不由实验人代写候选Task源码。新题在选择写入后再执行；所有退步保留，不能仅报总分。组件通过后才做完整Agent新题对照。

本轮3次调用已停止。不要在本轮目录重新执行付费入口，也不要修改已冻结源文件。
