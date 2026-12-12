# 固定 Meta：自然候选诊断实验

本次为真实 miniagent + DeepSeek-V4-Flash 实验。Meta 自更新 False，规则验证 True。
训练/验证/测试为 {'train': 8, 'dev': 8, 'test': 16}，seed 20261201。
Target 单次最大输出 2600 token；Worker 单次最大输出 2600 token，最多 12 轮。
任务 ID 和题目内容在调用前与本地历史记录去重；冻结清单及实际配置见 evidence.json。

## 结果

运行状态：error；停止原因：miniagent failed: llm_error: input character budget exceeded。

| 评估记录 | EM | F1 | 题数 | 规则回执 | 失败题 |
|---|---:|---:|---:|---:|---:|
| 00002-train.json | 62.50% | 69.30% | 8 | 0 | 0 |
| 00003-audit_baseline.json | 37.50% | 54.84% | 8 | 0 | 0 |

## 诊断证据

| Meta 声明（待验证） | 执行验证文字 | 结构化请求数 |
|---|---|---:|

## 选择、门槛与修复


以上是 Meta 的原始声明，不是报告作者认可的结论。控制器的原始组合结果与预测核验保存在 evidence.json。

## 调用成本

记录输入 130,785、输出 860，合计 131,645 tokens；缓存读取已包含在输入中。
用量条目 24，失败记录 1。费用未返回，未落盘消耗不视为零。

## 证据边界

每个文件的模型理由、诊断、干预和修复决定保留在 evidence.json。公开导出以哈希代替数据集上下文和完整评估轨迹，原始证据留在本地 runs。所有测试结果在版本选择之后产生；未反馈给修复。
一个候选不足以估计定位 precision/recall；本报告不将其他协议下的历史案例合并成当前版本的样本。

原始运行：`runs/fixed_meta_diagnosis_v2_20261129/recursive_ca_rsi-miniagent-hotpotqa-20261129-000228-576508`。
