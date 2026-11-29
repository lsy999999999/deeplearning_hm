# 取消无依据截断：已实施内容与复核

先读[本轮报告](../results/conservative-repair-20261129/REPORT_CN.md)，再看[逐项修改日志](../results/conservative-repair-20261129/RSI_ITERATIONS.md)。

已新增真实源码的独立组件 `results/conservative-repair-20261129/candidate/middleware/answer_normalizer.py`。它取消who问题按顺序只留第一人的行为，保留原辅助请求与其他处理。原作者代码B和上一轮模型补丁D均不覆盖。本次是Codex维护，不是实验Meta的自主修复。

已有16条真实边界中，B 6/16→E 8/16，无退步；两条改善为同一题及其改述，E与D在这些记录上相同。旧D失败的who make up函数探针由E修复。人工单人反例仍暴露取消规则的代价，所以程序阻止通用接纳，未修改默认Agent。不能把新组件称为已解决所有人员筛选问题。

## 零API复核

在仓库根目录执行，输出路径必须尚不存在：

```bash
.venv/bin/python scripts/audit_conservative_repair.py \
  results/conservative-repair-20261129 \
  --output /tmp/conservative-replay-new.json
```

该命令验证原始记录、修复驱动和评分实现，在临时目录重建候选与8份输出，并检查单人反例仍被保留。不会创建API客户端，不需要密钥。

软件行为检查：

```bash
.venv/bin/python -m pytest \
  tests/test_conservative_repair.py tests/test_upstream_diagnosis.py \
  FlashRSI/tests/test_rule_integration.py FlashRSI/tests/test_diagnosis_guards.py -q
```

## 怎样继续修

1. 本轮所有材料已暴露，归入开发集合；人工导演反例不是自然错误记录。
2. 从真实问答轨迹收集“多答人”的案例，保留草稿、辅助输出、上下文和角色证据，找原规则确实帮助过的输入。
3. 先冻结新实体与问法，再让Meta提出按角色证据选择的补丁。删除谁必须说明哪句证据支持其不是本题所问角色，不能靠第一个名字或动词白名单。
4. 固定真实上游回答做局部验收，任何退步都记录并审查；通过后再实际运行完整Agent，比较原版、候选、关闭版和修复版。完整运行结果与组件重放分开汇报。

本轮已有结论足够判定这次局部修正及其局限，未继续调用付费模型。


## 后续F已实施（2026-11-29）

保留本轮E及其拒绝结果。新F增加角色证据、逐字引用和另一次语义复核，修好原导演反例，有限开发验收已通过；仍有政治家题失败及语义复核负例验证缺口。[F实测报告](../results/evidence-selection-20261129/REPORT_CN.md) · [零API复核](evidence-selection.zh-CN.md)。
