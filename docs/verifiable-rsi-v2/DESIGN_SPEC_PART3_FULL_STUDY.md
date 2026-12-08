# Verifiable RSI V2 正式全量主实验规格书（Part 3 —— 供 GPT/Codex 执行）

> **目标**：基于已验证并推送的 `752b2b7` 引擎，完成 **(1) 全仓库防泄漏的 1,080 题三域正式数据冻结（推至 GitHub 供同学 A 零等待复用）**，以及 **(2) `Qwen2.5-7B-Instruct` × Matpool `DeepSeek-V4-Flash` 的 3 种子多轮正式全量主实验 + 600 题最终封存评测 + 离线消融 1/2/5/6 + 共享候选池导出**。

---

## 0. 环境与硬约束（沿用 `752b2b7` 基线）

- **GPU 机**：`lsyedith@10.77.110.187`，目录 `/home/lsyedith/RSI_v2`，解释器 `/home/lsyedith/rsi_v2_venv/bin/python`；优先选空闲 RTX 4090（`nvidia-smi` 检查空闲显存 ≥ 20 GB），不碰 18038 端口服务和 `.a-v1-env`。
- **Git 同步机**：`lsy@10.42.127.214`，仓库 `/home/lsy/RSI_deeplearning`（基线 `752b2b7`），保留 `要求以及参考论文/myidea.md` 与 228 份受保护历史文件不变。
- **推理精度与生成上限（正式锁定，与同学 A 完全对齐）**：
  - Task 模型：`Qwen2.5-7B-Instruct`，**`dtype=torch.float16`（FP16 推理）+ FP32 精确全词表 Shannon 熵**，`do_sample=False`，`batch_size=4`（左填充）。
  - **按域生成上限**：`{"hotpotqa": 256, "twowiki": 256, "gsm8k": 512}`（解决烟雾实验中 GSM8K 撞 256 上限截断的问题）。
- **Meta API（Matpool）硬约束**：
  - `base_url="https://token.matpool.com/v1"`, `model="DeepSeek-V4-Flash"`, `temperature=0`, `extra_body={"thinking": {"type": "disabled"}}`, `max_retries=0`, `max_tokens=3000`。
  - API Key 仅通过进程环境变量 `MATPOOL_API_KEY` 传入，不落盘、不打印、子进程不继承。
  - **全局硬预算上限：`max_api_calls <= 45`**（覆盖全部 3 个独立种子；超出即停，绝不无限重试）。
  - **严禁人工改写任何模型生成的 Task/Meta 补丁**；失败或越界提议保留原始回复并计入分母。

---

## Step 1：冻结正式 1,080 题三域数据集并立即推送（0 API，最优先！）

> **为什么 Step 1 跑完就立刻 commit + push？** 推送后同学 A 可以马上 `git pull` 拿到同一份冻结清单开跑 `Meta-Llama-3-8B-Instruct`，两边彻底零等待并行！

1. 实现 `scripts/prepare_course_benchmarks.py`：
   - **全仓库历史曝光扫描**：遍历仓库 `results/`、`docs/`、`research/`、`implementation/results/` 下所有 JSON / Markdown / parquet 历史记录（包含此前 300 题参考探测、10 候选自然实验、30 题烟雾和 36 题 Matpool 烟雾），提取全部历史已见题目 ID 与标准化问题文本 SHA256，写入 `configs/study_v2/EXPOSURE_LEDGER.json`。
   - **三域数据源与显式配置**（`HF_ENDPOINT=https://hf-mirror.com`，支持 `streaming=True` 避免整库阻塞）：
     - `hotpotqa`：`hotpotqa/hotpot_qa`，`config="distractor"`，`train` 抽学习+开发，`validation` 抽最终测试，保留 `type`（`bridge` / `comparison`）；
     - `twowiki`：`framolfese/2WikiMultihopQA`，`config="default"`，`train` 抽学习+开发，`validation` 抽最终测试，保留 `type`；
     - `gsm8k`：`openai/gsm8k`，`config="main"`，`train` 抽学习+开发，`test` 抽最终测试，`subtask="arithmetic"`。
   - **统一划分与防泄漏**（采样种子 `20261202`，排除全部历史曝光和跨数据集重复）：
     - 每域：`train_task=50`, `train_meta_probe=30`, `dev_task=40`, `dev_meta_probe=40`, `final=200`（单域 360 题，**三域合计 1,080 题，其中最终封存测试 600 题**）。
   - **物理隔离产物**：
     - `configs/study_v2/DATA_MANIFEST.json`（含数据源 revision、每池题目 ID、去重/排除计数、问题+上下文不含 final 金答案，以及 `pool_id_sha256`）；
     - `configs/study_v2/final_gold_sealed.json`（仅存 600 道 final 题金答案与哈希，演化与选择阶段严禁读取）；
     - 同步补齐 `configs/study_v2/manifest_audit.json` 断言 0 曝光重叠、0 跨 split 重复、四池 ID 完整。
2. **立即提交并推送 Step 1 产物**至 GitHub `main`（不改其他文件）。

---

## Step 2：运行前置微调（0 API，确保正式多轮演化既有正提升候选也有坏候选）

1. 在 `local_logits_runner.py` / `run_qwen_rsi_study.py` 中支持按域 `max_new_tokens_by_domain = {"hotpotqa": 256, "twowiki": 256, "gsm8k": 512}`，补 1 项单元测试验证按域上限生效。
2. 调整 `seed_meta_policy.py`（仅在正式开跑前冻结，开跑后不再人工改）：
   - 明确告知 Meta：候选 `TaskPolicy` 将同时在 **HotpotQA、2WikiMultiHopQA、GSM8K** 三域评估，鼓励按输入特征（有 `Context` 走多跳 QA 逻辑，无 `Context` 走数学分步推理）设计泛化策略；
   - 在多轮反馈中清晰展示**各域得分（HotpotQA / 2Wiki / GSM8K）+ 逐题退步例 + 熵变化摘要**，避免 Meta 盲目只优化单个域。
3. 跑完所有本地相关 `pytest`，冻结开跑前源码哈希至 `results/qwen2.5-7b-v2-main/pre_run_source_freeze.json`。

---

## Step 3：运行 `Qwen2.5-7B-Instruct` 3 种子 × 4 轮正式演化闭环（硬上限 `max_api_calls <= 45`）

针对 **3 个独立运行种子（`43 / 44 / 45`）** 分别从同一 `seed_task` 和冻结四池出发（不同种子在学习错题采样顺序与探索提示视角上做确定性种子化区分，保证产出多样化的真实候选池）：

### 每个种子的固定预算与流程（每种子最多 15 次 API 调用）
- **连续 4 轮 Task 演化**（`round = 1, 2, 3, 4`）：
  1. Meta 读取 `train_task`（150 题）当前失败与高熵摘要，生成 1 个 Task 候选 `cand`（1 API 调用）；
  2. 本地 `Qwen2.5-7B-Instruct`（FP16, `batch_size=4`, QA=256 / GSM8K=512）在 `dev_task`（120 题）上批量评估 `cand`，计算全部 5 种聚合指标（`B1 Mean-Score`、`B2 Mean-Entropy`、`B3 CVaR/Worst-Domain/Mean+λStd`）；
  3. **安检一**：运行无标签 `parent_weighted_dual_gate(budget_k=12)` 抽选 Top-12 高危切片；
  4. **安检二**：在 `OfflineReplaySimulator` 上对高危切片执行规则级 Leave-one-out 反事实开关重放（0 GPU / 0 API）+ 跨域退步检查；
  5. 若触发阻断（存在规则反事实致错或跨域/逐题退步），将反事实证据包交回 Meta 执行 **至多 1 次定向修复**（1 API 调用）得到 `cand_repaired` 并重评 `dev_task`；
  6. 记录所有尝试过的候选（含未通过门槛的）进入共享池，每种子累计约 **8 个真实候选**（3 种子合计 **~24 个真实候选**，若不足 24 个在预算内补齐至 ≥24 个有效+无效记录）。
- **Meta 自身递归更新检查点（每种子第 2 轮、第 4 轮后各 1 次，回答消融 5）**：
  - 在互不重叠的 `train_meta_probe`（90 题）与 `dev_meta_probe`（120 题）上：
    1. Meta 修改自身 `meta_policy.py`（1 API 调用），经 AST/子进程校验；
    2. 旧 Meta 与新 Meta 从同一当前 Task 出发各获 1 次影子修改机会（2 API 调用），在 `dev_meta_probe` 上配对比较下游效果；
    3. 仅当新 Meta 严格优于旧 Meta 且无新增退步时晋级为后续轮次使用的 `M(self)` 策略；`M(fixed)` 始终保持初始冻结 `seed_meta_policy.py` 且使用**完全相同四池 ID**。
- **选择冻结（严格防测试泄漏）**：
  - 全部 3 种子演化结束后，针对 6 条实验线 `B0 / B1 / B2 / B3 / M(fixed) / M(self)` 各自仅依据 `dev_task` 指标写入 `results/qwen2.5-7b-v2-main/seed_{s}/selection.before-final.json`（并记录总表 `selection_all_seeds.before-final.json`）。

---

## Step 4：拆封 600 题最终评测 + 离线消融（1, 2, 5, 6）+ 导出共享候选池 + 推送

1. **最终 600 题封存评测（0 API，纯本地 FP16 GPU）**：
   - 按 `selection_all_seeds.before-final.json` 收集全部去重后的最终选中快照，在 600 道 `final` 题（200 HotpotQA + 200 2Wiki + 200 GSM8K）上一次性批量运行 `Qwen2.5-7B-Instruct`；
   - 按种子与按方法分别计算：三域各自 EM/F1、总平均 EM/F1、**最差域 EM**、相对 `B0` 的逐题改善/退步数、Paired Bootstrap 95% 置信区间、3 种子均值 ± 标准差、以及完整分阶段成本（API 调用数、input/output/cache tokens、GPU 耗时）。
2. **离线运行 0 API 消融（供同学 A 后续合并 Llama-3-8B）**：
   - **消融 1（`A_agg_off`）**：在全部 ~24 个候选 × 120 `dev_task`（~2,880 配对样本）上重放 5 种聚合规则，比较选中版本在 600 最终题上的表现；
   - **消融 2（`A_dual_gate_off`）**：在全部候选 `dev_task` 日志上运行 `evaluate_gate_ablation`（$k \in \{5, 10, 15, 20, 30\}$），输出 4 变体 vs 随机抽查的退步召回曲线数据；
   - **消融 5（`A_meta_self_off`）**：汇总 3 种子下 `M(fixed)` vs `M(self)` 均值 ± 标准差与额外 Meta API 成本；
   - **消融 6（`A_zero_reg_off`）**：共享候选池上去掉逐题零退步门槛的零成本重放统计。
3. **导出给同学 A 与同学 B 的标准交接产物**：
   - `results/qwen2.5-7b-v2-main/candidates_pool.json`（含全部 ~24–30 候选的 `system_prompt`、`post_rules_code`、元信息与理由，供同学 A 直接在 `Meta-Llama-3-8B-Instruct` 上复用跑跨模型主实验！）；
   - `results/qwen2.5-7b-v2-main/summary_tables.json`、`ablation_offline.json`、`usage_receipt.json`、`RSI_ITERATIONS.md`、`REPORT_CN.md`；
   - 生成 Qwen 初版三张图（`fig1_confident_wrongness.png`、`fig2_gate_ablation.png`、`fig3_cost_generalization.png`）；
   - 挑出 2 个典型真实案例（1 个“高置信度错误/跨域过拟合被拦截”、1 个真实失败/局限案例）写入 `results/qwen2.5-7b-v2-main/CASE_STUDIES_FOR_PAPER.md` 供同学 B 直接合入第 4.4 节。
4. **同步与推送**：
   - 将所有结果与报告（**排除大于 50MB 的原始全量 token_entropies 调试文件，保留每题标量熵与完整文本输出 JSON**）同步至 `10.42.127.214:/home/lsy/RSI_deeplearning`；
   - 验证 228 份历史文件与 `myidea.md` 原样未改、秘钥扫描 0 命中、课程相关 `pytest` 通过后 `git push origin main`，回报 commit hash、三域 600 题主表数字（3 种子均值±标准差）、消融关键数字与实际 API 用量。
