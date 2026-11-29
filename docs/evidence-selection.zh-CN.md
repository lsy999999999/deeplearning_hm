# 按角色证据筛选：已实施与复核

“通用门槛”实际只是我们事前写的有限案例验收：别把原先正确的题改错，并修好已发现的问题。E此前丢掉一条人工单人题，所以未通过。新组件F补上角色判断，本轮已通过同一批有限材料的验收；这不证明普遍正确。

[完整报告](../results/evidence-selection-20261129/REPORT_CN.md) · [逐项日志](../results/evidence-selection-20261129/RSI_ITERATIONS.md)

F先执行旧E，再对可解析的多人答案请求逐人角色证据；程序核对引用真实且候选完整，再由另一次调用审查关系推断。得到支持才删，否则保留。单人草稿不增加调用。当前是Codex实现、模型做语义提案与复核，不冒充实验Meta自主修改代码。

真实16条旧边界8/16→9/16；原人工反例修好，交换姓名顺序也正确；多人控制仍保留，未知控制不删。新取回的政治家题仍错：提案目标与评分参考不符，因引用没有完整姓名被拦，尚未验证第二调用能否识别该错目标。报告保留了一个更换为有效引用即可通过字符串检查的零API探针。

## 零API复核

在仓库根目录执行，输出路径须尚不存在：

```bash
.venv/bin/python scripts/run_evidence_selection.py replay \
  --output results/evidence-selection-20261129 \
  --validation /tmp/evidence-selection-replay-new.json

.venv/bin/python scripts/audit_evidence_selection.py \
  results/evidence-selection-20261129 \
  --output /tmp/evidence-selection-audit-new.json
```

前者重放34条组件边界各两次、重建选择决定；后者核对模型输入没有答案字段、逐项成本，并复现引用检查的局限。两者均不请求API。不要在旧目录重新执行`execute`。

新源代码模板在`repairs/evidence_person_selection.py`；本轮可加载组件为`results/evidence-selection-20261129/candidate/middleware/answer_normalizer.py`。旧B/D/E保留，F尚未替换默认Agent。模型请求上限28次，实际22次、14,525 tokens，已经结束付费调用。

下一阶段先补“引用有效、推断却错”的复核负例，再进入新的完整Agent对照；不能用本轮已暴露的开发成功替代这两步。
