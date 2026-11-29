# 可执行 Meta 自我修复：怎么运行与复核

本轮已经完成，优先使用下列零 API 复核。结果见 [完整报告](../results/meta-self-repair-20261129-refinement/REPORT_CN.md)，机器修改原因见 [逐轮日志](../results/meta-self-repair-20261129-refinement/RSI_ITERATIONS.md)。

## 现在代码的分工

- `experiments/meta_self_repair_seed/runtime/repair_policy.py`：初始 Meta；选择学习证据并生成 self/task 请求。
- `scripts/run_meta_self_repair.py`：初始冻结驱动及组件评分，保留原控制器误判，供历史复现。
- `scripts/continue_meta_self_repair.py`：恢复上述误判，应用原回复，执行 Meta 自改和新策略生成 Task。
- `scripts/refine_meta_task.py`：向真正加载的 M1 返回执行失败，递归修改当前 Task。
- `scripts/audit_meta_self_repair.py`：不请求模型，重建代码、谱系、策略请求和评分。

Meta 与 Task 分开保存。实际执行的 M1 在恢复目录 `versions/M1/runtime/repair_policy.py`；最终 Task 在续修目录 `versions/T2/middleware/answer_normalizer.py`。仓库默认 Agent 尚未替换。

## 零调用复核

在仓库根目录、已安装项目依赖的虚拟环境中执行：

```bash
.venv/bin/python -B scripts/audit_meta_self_repair.py --output /tmp/meta-self-repair-audit.json
.venv/bin/python -m pytest tests/test_meta_self_repair.py tests/test_evidence_selection.py tests/test_conservative_repair.py tests/test_upstream_diagnosis.py FlashRSI/tests/test_rule_integration.py FlashRSI/tests/test_diagnosis_guards.py -q
```

审计输出必须选新的路径，因为归档写入拒绝覆盖。审计校验冻结驱动；不要直接编辑已执行驱动或结果文件，否则历史复核会报错。

## 下一轮怎么让它继续改

1. 新建下一轮驱动与结果目录，以上轮 T2 和候选 M1 为起点；不要覆盖本轮记录。
2. 把已公开的五类失败整理为学习证据：实际问题、原文、草稿、代码输出、预期行为、发生错误的函数边界。新增未见实体与表达用作最终检查，先冻结再调用。
3. 运行 M1 的 self 模式，让模型改自己的策略文件；控制器验证和保存新 Snapshot，重新加载其完整源码。不要把 Codex 手写的 Task 算法作为模型补丁。
4. 用新 Meta 的 task 模式生成补丁、实际应用和执行。把学习结果返回下一轮，逐项记录变好与变坏。失败也保留；最终检查不反馈到同一轮。
5. 固定 Meta 对照使用相同 Task 起点与任务修复次数；同时报告自改额外成本。组件通过后才在新题上运行完整 Agent 对照。

本轮 5 次请求额度已经用完；以上是下一轮方案，不是已经执行的新实验。API 凭据只通过隐藏输入或进程环境临时提供，不写入配置、日志或 Git。
