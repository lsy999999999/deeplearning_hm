# 2026-11-29 执行与复现入口

本轮按[实施指南](diagnosis-guards-v2.zh-CN.md)执行。结果和限制见[完整执行报告](../results/diagnosis-v2-execution-20261129/REPORT_CN.md)。旧实验不覆盖，不把人工框架维护记为机器自改进。以下为本轮执行命令；新实验应使用新的输出目录和冻结计划，并重新做曝光检查。

## 原始八题的零调用复核

原始目录仍为 `runs/fixed_meta_diagnosis_20261128/recursive_ca_rsi-miniagent-hotpotqa-20261128-175511-844717`。按指南的 snapshot、baseline、candidate 和 diagnosis 参数执行，另存 `results/private/diagnosis-v2-retrospective-selection-20261129.json`。公开副本见[复核证据](../results/diagnosis-v2-execution-20261129/historical-selection.json)。没有执行候选、打开最终题或调用模型。

## 原生 v2：完整保留预算停止

原配置 seed 20261130 与历史题重叠，入口在模型调用前停止。[停止证据](../results/local_validation/diagnosis-v2-preflight-20261129.json)。在看到新输出前另存 seed 20261201 的配置；其余 v2 参数保持不变。

```bash
.venv/bin/python scripts/run_fixed_meta_case.py \
  --config configs/fixed_meta_diagnosis_v2_20261129.yaml \
  --plan results/fixed-meta-diagnosis-v2-20261129-plan.json \
  --visualization-output results/fixed-meta-diagnosis-v2-20261129/evolution.html
```

Worker 在多轮检查后触发输入字符上限，没有形成真实候选。完整错误和用量保留在原生运行；导出器已改为读取实际配置，并能报告失败运行，避免硬编码旧 seed、日期和 8000 token 参数。

## 受限接口：原生证据门槛与连续自然候选

提案改为单次无工具 JSON 补丁；不改原生多轮编辑入口，不把两者混成同一协议。固定 Meta、初始 MiniAgent、模型和每次 2600 token 上限；采用原生 v2 的选例、事实绑定、干预和修复门槛。

先冻结 8 个候选的范围、8/32/32 个任务和选择规则，完成一个候选并检查成本，再按相同冻结计划继续：

```bash
.venv/bin/python scripts/run_diagnosis_study_v2.py \
  --config configs/diagnosis_study_v2_20261129.yaml \
  --output runs/diagnosis_study_v2_20261129 \
  --candidates 8 --max-tokens 1200000 --pilot-only

.venv/bin/python scripts/run_diagnosis_study_v2.py \
  --config configs/diagnosis_study_v2_20261129.yaml \
  --output runs/diagnosis_study_v2_20261129 \
  --candidates 8 --max-tokens 1200000
```

首个候选 79,013 tokens，扩样成本投影 760,104 tokens，低于阶段停止门槛。所有冻结题都参与后续运行的曝光排除，包括尚未实际评估的最终题。缓存只复用同快照、同任务组的结果，失败也不会因恢复而静默重跑。

## 12 个受控单元

```bash
.venv/bin/python scripts/run_controlled_diagnosis_v2.py \
  --config configs/diagnosis_study_v2_20261129.yaml \
  --output runs/controlled_diagnosis_v2_20261129
```

四类各三个独立诊断单元：单条有害、规则交互、未启用、正常。每个单元都有三条学习边界；验证和最终分区各含一个新名称和一条已见锚点保留检查。重复锚点不计作独立新输入。人工参考类别和有害规则标签不进入 Meta 请求；使用构造的规则前答案，不冒充真实任务推理输出。

修复改变规则列表后，原协议的同列表回放会拒绝。另有零调用复查按修复后的实际列表重新执行；它不更新原选择，也不把事后结果算成原实验成功：

```bash
.venv/bin/python scripts/review_controlled_rule_lists.py \
  runs/controlled_diagnosis_v2_20261129 \
  --output results/controlled-diagnosis-v2-20261129/retrospective-rule-lists.json
```

## 四版本完整任务

```bash
.venv/bin/python scripts/run_fixed_quad_comparison.py \
  --config configs/fixed_quad_v2_20261129.yaml \
  --source runs/controlled_diagnosis_v2_20261129 \
  --output runs/fixed_quad_v2_20261129
```

按既定单元顺序选第一个受控单元的 A/B/C/D，调用前冻结四个不同快照和新 HotpotQA 题。四组使用同一批 12 道验证题和 12 道最终题、同模型和推理设置、重复一次。原受控门槛未通过的 D 仅用于测量，不进入新选择。C/D 的有效规则相同，不能把不同快照的随机推理差异当作修复机制收益。此项验证四版本完整任务入口，来源属于受控案例，不计入自然候选数量。

## 汇总与核验

```bash
.venv/bin/python scripts/report_diagnosis_v2_execution.py
.venv/bin/python -m pytest -q \
  tests/test_diagnosis_study_v2.py \
  tests/test_continuous_diagnosis.py tests/test_fixed_case_exposure.py \
  FlashRSI/tests/test_diagnosis_guards.py \
  FlashRSI/tests/test_fixed_meta_mode.py \
  FlashRSI/tests/test_miniagent_loop_guard.py
```

汇总核对冻结文件哈希、输入曝光、Worker 请求次数、参考标签隐藏、选择冻结顺序、最终题未反馈，并从原始 trajectory 重算用量。逐文件 diff、模型原话、诊断、干预、门槛和选择追加到运行内及总 `RSI_ITERATIONS.md`。公开证据省略数据集上下文；原始快照、冻结题和完整消息留在被忽略的本机 `runs/`。
