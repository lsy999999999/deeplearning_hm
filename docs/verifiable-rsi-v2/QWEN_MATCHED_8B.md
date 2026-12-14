# 固定候选的 Qwen 跨模型复现

目标是复现 a2304b4 中 Llama3-8B 的四行主表，观察换成 Qwen2.5-7B-Instruct 后，平均分、平均熵与风险约束各自选中了哪些候选。原实验见 scripts/run_llama3_replication.py 和 results/llama3-8b-v2.2-replication-public/。原报告记录 API 调用为零。候选已由此前的 Meta 阶段生成，本次不再调用 DeepSeek，不进行新搜索。

## 输入与执行次序

1. 本机对五个池的排序 ID 重新计算 SHA-256，匹配 14e95d0142752e13d8353c4975e586ad60e799d76b4e4d479a47aa159d204bd0。服务器私有目录 ~/private-qwen-v22 存放开发选择与终测两个池、独立答案文件和按原顺序保留的提示及规则。下载数据集重新采样会改变比较对象。
2. 逐条核对 Llama3 A6 的种子、策略 ID、提示与后处理规则哈希。种子 43/44/45 分别有 6/5/7 条有效候选记录，去重为 15 条，再加初始策略。FP16 推理、FP32 全词表熵，三个域的生成上限依次为 256、256、512。每域前 4 道开发题比较 batch 1 和 4。答案一致率至少 90%，答案片段熵平均绝对误差低于 0.005 才继续使用原实验的 batch 4。未通过即暂停。
3. 各策略评估相同 120 道开发题。直接调用原脚本的 select_by_rmax_on_dev，写入 selection_by_rmax.before-final.json、A2 和 A6，再读取 600 道终测题的答案。各域分别为 HotpotQA、2Wiki、GSM8K，各 40 道开发题、200 道终测题。
4. 主表用 B0、包含原策略的无约束 B1/B2 和 r_max=2、β=0.25 的 Full。门槛要求净改善为正，最差域 EM 最多下降 2.5 个百分点。按原代码同时计算 0、1、2、3、5、8、∞。∞ 仍保留其余两条限制。各方法在开发集选到的策略取并集做终测，不规定必须和 Llama3 一样选中五个。
5. 复用原评分及按域分层配对重采样 10,000 次。按三个种子报告 Macro EM、最差域 EM、改善、退步、熵未升高的退步，附实际更新次数。额外核对同门槛的 B1/B2 和 Full，区分未更新与更新后保持能力。题目已用于历史评估，本次只支持固定候选的跨模型比较。

## 运行与核验

在服务器项目目录执行以下命令。输出与逐题记录保留在私有目录。优先检查已有进程，避免重复占用显卡。

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=.:FlashRSI .venv-study/bin/python -u scripts/run_qwen_matched.py
cat ~/private-qwen-v22/matched-run/STATUS.json
```

运行日志位于 .runtime/qwen.log。确认无 OOM 回退、存在 COMPLETED.json、summary.json 和 table.md 后再引用新结果。旧 E0 主实验与旧 P0 敏感性评测的初始 EM 分别为 62.50% 和 62.17%，不能互换。本机运行 python3 scripts/audit_qwen_matched.py 可核对历史逐题成绩和同门槛选择记录。
