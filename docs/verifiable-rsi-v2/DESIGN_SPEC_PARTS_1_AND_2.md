# Verifiable RSI V2 工程设计规格书（Part 1 & Part 2 —— 供 GPT/Codex 直接执行）

> **用途**：本文档是给执行 Agent（GPT/Codex）的**精确实施规格书**，覆盖 **Part 1（批量 logits 推理加速 + 父置信度加权双信号门控）** 与 **Part 2（Matpool `DeepSeek-V4-Flash` Meta Agent 自动演化 + 采用前离线反事实验证闭环）**。
>
> **执行原则**：先离线开发与单测（0 API）→ 再 GPU 批推理一致性校验（0 API）→ 最后跑 1 轮极小预算真 API 烟雾闭环（**严格 `max_api_calls <= 6`**），验证无误后同步至 GitHub `main`；**暂不在此阶段跑 1,080 题全量实验**。

---

## 0. 环境、仓库与安全硬约束

1. **GPU 实验机**：`lsyedith@10.77.110.187`
   - 工作目录：`/home/lsyedith/RSI_v2`
   - 隔离 Python 环境：`/home/lsyedith/rsi_v2_venv/bin/python`（已装 PyTorch 2.7+cu126、Transformers 4.53、Datasets 3.6、Matplotlib，禁止修改 `/home/lsyedith/query-av1-4090/.a-v1-env`，禁止触碰已在运行的 18038 端口服务）
   - 本地预置模型：
     - `qwen2.5-7b`: `/home/lsyedith/query-av1-4090/models/Qwen2.5-7B-Instruct`
     - `llama3-8b`: `/home/lsyedith/query-v1-budget-gpu2-4090/models/Meta-Llama-3-8B-Instruct`
   - GPU 使用：优先空闲卡（如 `CUDA_VISIBLE_DEVICES=0` 或 `1`，执行前先 `nvidia-smi` 检查空闲显存 ≥ 20 GB）。
2. **Git 同步机**：`lsy@10.42.127.214`，仓库 `/home/lsy/RSI_deeplearning`（当前基线 commit `053261c`）。
   - 严禁改动或提交未跟踪文件 `要求以及参考论文/myidea.md`，严禁修改 `docs/demo_archive/originals-1ad8a37.json` 保护的 228 个历史文件。
3. **Meta Agent API（Matpool）硬约束**：
   - `base_url`: `https://token.matpool.com/v1`（OpenAI 兼容接口）
   - `model`: `DeepSeek-V4-Flash`
   - 推理参数：`temperature=0`, `extra_body={"thinking": {"type": "disabled"}}`, `max_retries=0`, `max_tokens=3000`
   - 凭据管理：API Key **仅通过进程内存环境变量 `MATPOOL_API_KEY` 传入**；严禁写入代码、配置文件、日志、stdout 或 Git。
   - **防空转约束**：每次 Meta 决策使用**单轮结构化 JSON 输出**（不走多轮工具循环），单次输入上限 `60,000` 字符；严格保留原始请求（脱敏后）、原始响应、模型回执名、input/output/cache tokens 和 API 延迟。
   - **禁止人工代改模型补丁**：所有 Task 候选与 Meta 自改代码必须由模型生成、控制器逐字验证；解析或 AST 校验失败直接计入无效提议分母，**不重试刷成功**。

---

## Part 1：引擎升级（批推理加速 + 父置信度加权双信号门控）

### 1.1 升级 `research/verifiable_rsi_v2/local_logits_runner.py`

**目标**：支持左填充小批量推理（`batch_size=4~8`）与 `max_new_tokens=256`，加速后续 600+ 题评估，同时兼容 `Qwen2.5-7B-Instruct` 和 `Meta-Llama-3-8B-Instruct` 的多停止符。

**必须实现细节**：
1. 初始化时设置：
   - `self.tokenizer.padding_side = "left"`
   - 若 `pad_token_id is None`，设为 `eos_token_id`
   - 显式收集所有停止符 ID 到 `self.stop_token_ids`（包含 `eos_token_id` 以及 `<|eot_id|>`、`<|im_end|>`、`<|endoftext|>` 中有效 token ID），传给 `generate(..., eos_token_id=...)`。
2. `run_batch(..., max_new_tokens=256, batch_size=4)`：
   - 对每个 batch 左填充 tokenize，记录 `prompt_len = inputs["input_ids"].shape[1]`；
   - `do_sample=False`, `return_dict_in_generate=True`, `output_scores=True`；
   - 向量化逐 step 计算全词表精确 Shannon 熵：
     $$H_{i,t} = -\sum_{v \in V} p_{i,t}(v)\log p_{i,t}(v), \quad p_{i,t} = \text{softmax}(\text{logits}_{i,t}.\text{float}())$$
   - 对每条样本 $i$，扫描 `gen_ids = outputs.sequences[i][prompt_len:]` 找到**首个**属于 `stop_token_ids` 或 `pad_token_id` 的位置，截断有效长度 `eff_len`（确保末尾 EOS/EOT 和 pad 不计入任何熵统计）；
   - 保持 `answer_span_entropy` 定义不变：仅对最后一个 `Final Answer:` 或 `####` 之后的有效答案 token 求平均熵。
3. **Part 1.1 验收标准（0 API）**：
   - 在 `10.77.110.187` 上用 `Qwen2.5-7B-Instruct` 对 `results/verifiable-rsi-v2-smoke/` 中的前 12 题跑 `batch_size=1` vs `batch_size=4` 对比测试：
     - 标准化预测答案一致率 ≥ 90%（最好 100%）；
     - `answer_span_entropy` 平均绝对差 `< 5e-3`；
     - 实测吞吐提升倍数记录进验证 JSON（预期 ≥ 2.5×）。

### 1.2 升级 `research/verifiable_rsi_v2/aggregators.py`

**背景问题**：在已保存的 `smoke_rollouts.json` 上，V1 无加权 `dual_signal_gate` 按绝对 $|\Delta H|$ 排序，容易被“父版本本来就答错的高熵噪声题（`still_wrong`）”占满抽查预算 $k$。

**新增核心算法：`parent_weighted_dual_gate`**（100% 无标签 Label-Free）：
- 定义父版本置信权重：
  $$w_i = \frac{1}{\max(0, H_i^{\text{parent}}) + \epsilon}, \quad \epsilon = 0.05$$
- 支持 3 种模式（便于直接跑消融 2）：
  - `mode="dual"`（完整方法，按风险降序取 Top-$k$）：
    1. 答案变脸且熵暴涨（$d_i = 1 \land \Delta H_i > \tau$）：$R_i = w_i \cdot (1.5 + 2.0\Delta H_i)$
    2. **低父熵自信变脸**（$d_i = 1 \land \Delta H_i \le 0$，专抓高置信度过拟合捷径）：$R_i = w_i \cdot (1.2 + |\Delta H_i|)$
    3. 一般答案变脸（$d_i = 1 \land 0 < \Delta H_i \le \tau$）：$R_i = w_i \cdot (1.0 + \Delta H_i)$
    4. 静默熵暴涨（$d_i = 0 \land \Delta H_i > \tau$）：$R_i = w_i \cdot \Delta H_i$
  - `mode="spike_only"`：仅保留 $\Delta H_i > \tau$，$R_i = w_i \cdot \Delta H_i$（去掉低熵自信变脸检测）；
  - `mode="confident_disagreement_only"`：仅保留 $d_i = 1 \land \Delta H_i \le 0$，$R_i = w_i \cdot (1.0 + |\Delta H_i|)$（去掉熵暴涨检测）。
- 新增一键消融评估函数 `evaluate_gate_ablation(deltas, budget_k, spike_threshold=0.05, random_trials=200, seed=20261202)`：同预算下一次输出 `parent_weighted_dual`、`spike_only`、`confident_disagreement_only`、`v1_unweighted_dual`、`random` 五组的退步召回率（`recall`）与错题精确率（`precision_on_errors`）。
- **Part 1.2 验收标准（0 API，0 GPU）**：
  - 编写并跑通 `tests/test_verifiable_rsi_v2.py` 新增单测；
  - 在已有 `results/verifiable-rsi-v2-smoke/smoke_rollouts.json` 上离线重放对比 V1 vs V2 门控在 `P1 / P2 / P3` 上 $k \in \{4, 6, 8\}$ 的退步召回率，保存结果到 `results/verifiable-rsi-v2-smoke/gate_v2_replay.json`。

---

## Part 2：Matpool Meta-Agent 自动演化 + 采用前离线验证闭环

### 2.1 四池严格冻结与零泄漏数据接口（修掉旧 `RecursiveCARSI` 耦合）

**核心规则**：无论 `meta_self_update` 是 `False`（固定 Meta）还是 `True`（自改 Meta），所有实验组必须使用**完全相同的四池 ID 划分**：
- 正式数据规模（与同学 A 的 `TEAMMATE_A_EXPERIMENT_PLAN.md` 100% 对齐，随机种子 `20261202`）：
  - 三域：`hotpotqa`（`distractor`）、`twowiki`（`framolfese/2WikiMultihopQA`, `default`）、`gsm8k`（`openai/gsm8k`, `main`）
  - 每域划分：`train_task=50`, `train_meta_probe=30`, `dev_task=40`, `dev_meta_probe=40`, `final=200`（三域合计 1,080 题，最终封存测试 600 题）。
- **运行前强断言**：
  - 所有实验组启动时计算并记录 `pool_id_sha256`，断言 `B0 / B1 / B2 / B3 / M(fixed) / M(self)` 的 `train_task` 和 `dev_task` ID 集合逐项相等；
  - 断言 `final` 集合与历史曝光账本 `EXPOSURE_LEDGER.json` 及 `train/dev` 交集为空；
  - `final` 标准答案仅在写入冻结文件 `selection.before-final.json` 之后读取。
- *(注：可顺手实现统一冻结脚本 `scripts/prepare_course_benchmarks.py` 的共享接口；若同学 A 已提交 `configs/study_v2/DATA_MANIFEST.json` 则直接读取，未提交则可用同一脚本先行生成冻结清单并推 GitHub 共享，避免互等。)*

### 2.2 可审计、可离线反事实重放的 `TaskPolicy` 候选设计

**为什么设计成“Prompt + 可开关纯函数规则”双层结构？**
- 单纯改正则在自然运行中触发率太低；单纯改 prompt 无法在离线重放器里做低成本规则级 Leave-one-out 归因。
- 因此每个 `TaskPolicy` 快照包含：
  ```python
  @dataclass
  class TaskPolicy:
      policy_id: str
      parent_id: str | None
      system_prompt: str
      post_rules_code: str   # Python 源码，必须导出 AUDIT_RULES: list[tuple[str, Callable[[str, str, str], str]]]
      meta_snapshot_id: str
      change_reason: str
      expected_improvements: list[str]
      expected_invariants: list[str]
  ```
- **安全与可执行校验器（`policy_sandbox.py`）**：
  - AST 检查：只允许 `re`、`string`、`math` 等安全纯函数操作；禁止 `open`、`os`、`sys`、`subprocess`、`eval`、`exec`、`__import__`、`getattr`（新增用法）；
  - 限制规则数量 `<= 4` 条，每条规则签名为 `(answer: str, question: str, context: str) -> str`，在独立子进程 + 10 秒超时下执行；
  - 任何语法/安全/超时错误直接标记 `invalid_candidate` 并计入分母，**不重试**。
- **执行流程**：Task Agent（`Qwen2.5-7B-Instruct`）生成原始草稿 `raw_output` 及精确末层熵 `answer_span_entropy` → 再依次通过 `AUDIT_RULES` 得到最终答案（离线重放器保存原始草稿，后续规则开关对比 **0 GPU / 0 API 成本**）。

### 2.3 Matpool Meta-Agent 客户端（`research/verifiable_rsi_v2/meta_agent.py`）

- 封装 `MatpoolMetaClient`：
  - 强制参数：`base_url="https://token.matpool.com/v1"`, `model="DeepSeek-V4-Flash"`, `temperature=0`, `extra_body={"thinking": {"type": "disabled"}}`, `max_retries=0`。
  - 强制预算守卫：`max_api_calls` 硬上限（超出直接抛出 `BudgetExceededError`，防止失控消费）。
  - 每次调用自动落盘脱敏日志：`request_sanitized.json`、`response_raw.json`、`usage_receipt.json`（含 `requested_model`, `response_model`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `api_latency_sec`）。
- **可执行 Meta 策略文件**（支持消融 5：`固定 Meta` vs `自改 Meta`）：
  - 种子文件：`research/verifiable_rsi_v2/seed_meta_policy.py`，导出两个纯函数：
    - `select_learning_cases(train_records, max_cases=12) -> list[dict]`（决定把哪些学习错题与高熵样本呈现给 Meta）
    - `build_proposal_messages(parent_policy, selected_cases, feedback_history) -> list[dict]`
    - `build_repair_messages(parent_policy, candidate_policy, counterfactual_report) -> list[dict]`
  - `meta_self_update=True` 时，Meta 读取本轮提议/门控/修复成败反馈，修改自身 `meta_policy.py` 源码，经 AST 校验后在独立子进程中加载，与旧版 Meta 在 `train_meta_probe` / `dev_meta_probe` 上做配对影子验证（同一初始 Task、相同修改机会）；仅当下游表现更优且无新增退步时晋级为下一轮实际运行的 Meta 版本。

### 2.4 核心采用前验证闭环（`research/verifiable_rsi_v2/run_qwen_rsi_study.py`）

每轮演化（支持 3 个独立种子 `43 / 44 / 45`，每种子多轮，累计产出 **24–30 个真实候选快照**）严格执行以下 6 步：

1. **Meta 提议**：调用当前生效的 `meta_policy` 构造消息 → Matpool API 返回严格 JSON 候选 `cand`（`system_prompt` + `post_rules_code` + `change_reason` + `expected_improvements` + `expected_invariants`）。
2. **Task 批量评估**：本地 `Qwen2.5-7B-Instruct` 在冻结 `dev_task` 上批量推理 `cand`，计算每题 `em, f1, answer_span_entropy, delta_entropy, pred_changed`。
3. **安检一（多任务聚合 + 父置信度加权双信号门控）**：
   - 计算并记录全部 5 种聚合指标（`B1 Mean-Score`、`B2 Mean-Entropy`、`B3 CVaR / Worst-Domain / Mean+λStd`），供离线对比；
   - 运行无标签 `parent_weighted_dual_gate(budget_k=K)` 抽取 Top-$K$ 高危切片（覆盖尾部熵暴涨 + 低父熵自信变脸）。
4. **安检二（Dream-RSI 风格离线反事实重放 + 定向打回修复）**：
   - 在 `OfflineReplaySimulator` 上对高危切片执行规则级 Leave-one-out 反事实开关重放（0 GPU / 0 API）+ 父子答案与熵变对比；
   - 若检测到被实锤致错的规则或跨领域退步，**阻断采用**，将结构化反事实证据包交回 Meta 执行 **至多 1 次定向修复**，得到 `cand_repaired` 并重新执行 Step 2–3。
5. **版本选择与候选池归档**：
   - 按各实验组各自预注册规则（`B1 / B2 / B3 / M`）在 `dev_task` 上独立做出采用/拒绝决定（`M` 要求零逐题退步或满足最差域不退步门槛），不通过则回退父版本，**但所有尝试过的候选（含失败与被拒版本）全部保留在 `candidates_pool.json` 中**（供同学 A 在 `Meta-Llama-3-8B-Instruct` 上复测以及跑消融 1/2/6！）；
   - 自动追加可读记录到 `RSI_ITERATIONS.md`（谁改了哪、真实 diff、模型理由、熵变与反事实证据、最终是否采用）。
6. **最终封存评估**：所有组的 `selection.before-final.json` 写入冻结后，才允许拆封 `final` 测试集打分，绝不将 `final` 反馈回同一轮。

---

## 3. 给 GPT/Codex 的分步执行与验收清单

请严格按以下 4 步顺序实施并逐项验收：

1. **Step 1（0 API，代码升级与单测）**：
   - 升级 `local_logits_runner.py`（批处理 + 多停止符 + `max_new_tokens=256`）和 `aggregators.py`（`parent_weighted_dual_gate` + `evaluate_gate_ablation`）；
   - 新增 `policy_sandbox.py`、`seed_meta_policy.py`、`meta_agent.py`、`run_qwen_rsi_study.py`；
   - 扩充 `tests/test_verifiable_rsi_v2.py` 至 **≥ 10 项测试**（覆盖批处理逻辑、V2 门控、4 变体消融、AST 沙箱安全、四池 ID 一致性断言、离线反事实打回流程、预算上限拦截），全部 `pytest` 通过。
2. **Step 2（0 API，GPU 校验与历史重放）**：
   - 在 `10.77.110.187` GPU 上跑 `batch_size=1` vs `batch_size=4` 一致性与提速校验，保存报告 `results/verifiable-rsi-v2-smoke/batch_equivalence.json`；
   - 在已有 `smoke_rollouts.json` 上零成本重放 V1 vs V2 门控，保存 `results/verifiable-rsi-v2-smoke/gate_v2_replay.json`。
3. **Step 3（受控真 API 烟雾闭环，`max_api_calls <= 6`）**：
   - 使用极小切片（3 域各 6 学习 + 6 开发 = 36 题，不碰任何正式 `final` 题），注入 `MATPOOL_API_KEY` 跑通 **1 轮真实 Matpool `DeepSeek-V4-Flash` + 本地 `Qwen2.5-7B-Instruct` 完整闭环**：
     - 验证 1 次真实 Task 提议 + 离线反事实安检 +（若触发）1 次定向修复 + 1 次 Meta 自改校验；
     - 验证导出 `candidates_pool.json`、`usage_receipt.json`、`RSI_ITERATIONS.md` 且无密钥泄漏。
4. **Step 4（同步与推送）**：
   - 将新增/更新的干净代码与烟雾验证报告同步到 `10.42.127.214:/home/lsy/RSI_deeplearning`（保留 `myidea.md` 与所有 228 份原演示文件），跑全量 `pytest` 与秘钥扫描后 `git push origin main`，回报 commit hash、实际 API 调用数/tokens、V1→V2 门控召回率变化与批推理提速倍数。
