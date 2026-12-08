# 同学 A 实验执行计划（数据冻结 + 聚合器 + `Meta-Llama-3-8B-Instruct` 主实验与消融 + 出图制表）

> **你的核心角色**：负责整个项目的 **“三域数据基准与防泄漏 + 多任务不确定性聚合模块 + `Meta-Llama-3-8B-Instruct` 跨模型主实验 + 消融实验（零推理重放与机制套件）+ 论文核心图表与第 4.1–4.3 节”**。
>
> **为什么你跑 `Llama-3-8B`、我跑 `Qwen2.5-7B`？**
> 论文的核心主张是：**“在 RSI 中，不能把多任务平均分或平均熵直接拿来做版本选择（过拟合策略会制造‘极低熵但答错’的高置信度错误），必须用风险敏感聚合 + 离线反事实重放做采用前拦截。”**
> 我在 `Qwen2.5-7B-Instruct` 上跑主线，你严格按**同一套冻结题库、同一套日志格式、同一套评分脚本**在 **`Meta-Llama-3-8B-Instruct`** 上独立跑完跨模型主实验与消融对照，直接证明我们的发现和方法**不依赖单一模型家族**，同时满足课程 3 人组队“每人都有独立可核验的代码与实验记录”的要求。

---

## 一、环境与算力准备（低成本方案）

- **数据冻结、聚合器开发、机制套件、零推理消融重放与画图脚本**：全部在你自己电脑本机（CPU）就能写完并通过 `pytest` 测试。
- **`Meta-Llama-3-8B-Instruct` GPU 推理**：
  - 显存需求：单卡 **24 GB 显存**（`bfloat16` 下 8B 模型约占 ~16 GB；开启小批量 `batch_size=4~8` 左填充推理时，600 道最终测试题约 **1–2 分钟/策略**，完整跑完 20–30 个开发候选 + 5 组最终对照，单卡 GPU 总耗时约 1.5–3 小时）。
  - 算力建议：如本机无 24G 显卡，可按小时租用云端单卡 RTX 4090（约 ¥2/小时），完整跑完预演 + 正式三域主实验 + 复测，GPU 总计约 4–6 小时，花费约 **¥10–15**。
  - 依赖包：`torch >= 2.5`、`transformers >= 4.48`、`huggingface-hub >= 0.30, < 1.0`、`datasets >= 3.0, < 4.0`、`matplotlib`、`scipy`、`pytest`。
  - 模型下载（国内镜像）：
    ```bash
    export HF_ENDPOINT=https://hf-mirror.com
    ```
    模型：`meta-llama/Meta-Llama-3-8B-Instruct`（如 HF 需申请权限，可改用公开镜像 `NousResearch/Meta-Llama-3-8B-Instruct` 或 ModelScope 同权重版本，**并在配置中记录确切模型源与版本哈希**）。
- **Git 协作规范**：仓库最新提交 `fadeb13` 已推送我的全部参考代码与预演样例（`research/verifiable_rsi_v2/`、`tests/test_verifiable_rsi_v2.py`、`results/verifiable-rsi-v2-smoke/`），你直接 `git pull` 即可参考运行。请新建独立分支 `feat/llama3-data-agg-eval`，所有代码、配置和轻量化结果 JSON 均通过 GitHub PR 提交（不要把模型权重和大体积缓存 commit 进仓库）。

---

## 二、参考 `Qwen2.5-7B` 的统一接口契约（务必逐字段对齐！）

为了保证你的 `Llama-3-8B` 结果和我的 `Qwen2.5-7B` 结果能直接合并进同一张论文主表和对比图，必须严格遵守以下 **3 个统一约定**：

1. **统一推理与末层熵计算（零随机性 + 消除 CoT 长度干扰）**
   - 解码设置：`do_sample=False`（贪婪解码）、`torch.bfloat16`、`max_new_tokens=256`（防止长推理被截断）；Llama-3 需注意结束符包含 `<|eot_id|>`，计算熵时去掉末尾的 EOS/EOT token。
   - 精确全词表 Shannon 熵（每个生成 token $t$）：
     $$H_t = -\sum_{v \in V} p_t(v) \log p_t(v), \quad p_t = \text{softmax}(\text{logits}_t)$$
   - **统一主指标 `answer_span_entropy`**：先定位输出中最后一个 `Final Answer:`（或 GSM8K 的 `####`）之后的答案片段 token，再对该片段求平均熵，使短答策略与带推理步骤策略可公平对比。
2. **统一单题 Rollout 日志格式（JSON）**
   - 完全复用 `research/verifiable_rsi_v2/schemas.py` 中的 `RolloutRecord` 字段：`task_id, domain, subtask, policy_id, model_id, raw_output, extracted_answer, gold_answer, em, f1, mean_entropy, answer_span_entropy, max_entropy, first_token_entropy, num_tokens, latency_sec`。
3. **统一评分器**
   - 直接复用 `research/verifiable_rsi_v2/scoring.py`（HotpotQA/2Wiki 标准归一化 EM & F1；GSM8K 规范化数值提取 EM），不要另写一套正则。

---

## 三、分阶段执行计划（主实验 + 消融实验全覆盖）

### 阶段 1：冻结三域公开数据集与防泄漏清单（本机 CPU，最高优先级！）
> **为什么你先做这步？** 你的 `DATA_MANIFEST.json` 冻结后，我的 `Qwen2.5-7B` 和你的 `Llama-3-8B` 才能跑在**完全相同的题目 ID** 上。

- **脚本**：`scripts/prepare_course_benchmarks.py`
- **数据源与配置**（显式写死，不靠默认）：
  1. **HotpotQA**：`hotpotqa/hotpot_qa`，配置 `distractor`，保留 `type`（`bridge` / `comparison`），`train` 抽学习与开发，`validation` 抽最终测试；
  2. **2WikiMultiHopQA**：`framolfese/2WikiMultihopQA`，配置 `default`，保留 `type`，`train` 抽学习与开发，`validation` 抽最终测试；
  3. **GSM8K**：`openai/gsm8k`，配置 `main`，`train` 抽学习与开发，`test` 抽最终测试。
  *(提示：拉取时可用 `streaming=True` 避免整库下载过慢，采样后落盘为本地冻结 JSON。)*
- **正式题量规模（随机种子 `20261202`，大样本保证统计显著性）**：
  - 每个数据集固定划分：**学习 80 题（Task 50 + Meta 探针 30） + 开发 80 题（Task 选择 40 + Meta 审计 40） + 最终测试 200 题**（单数据集 360 题，**三域合计 1,080 题，其中最终封存测试共 600 题**）。
  - *说明：因为 Task 端全部在本地 7B/8B 开源模型零 API 费推理，直接把规模拉足——200 题/域（总计 600 题最终测试）能让配对 Bootstrap 95% 置信区间足够收窄，兼顾课程高分与科研投稿水准。*
  - **候选规模要求**：正式开发选择阶段，至少覆盖 **24–30 个真实候选修改版本**（跨多轮演化与多随机种子，对应 `30 × 120 跨三域开发题 = 3,600` 条配对任务样本/模型），确保各聚合策略和门控方法在大候选池上有充分统计区分度。
  - **正式演化重复度**：主演化闭环按 **3 个独立运行种子（`43 / 44 / 45`）** 重复，确保“固定 Meta vs 自改 Meta”（消融 5）与主结果均能报告 **3 次独立运行均值 ± 标准差**，排除单次运行偶然波动。
- **防泄漏与许可证核验**：
  - 扫描仓库 `results/` 下所有历史文件，生成 `configs/study_v2/EXPOSURE_LEDGER.json`，排除全部历史曝光题和跨数据集重复题；
  - 将最终测试集标准答案单独封存为 `configs/study_v2/final_gold_sealed.json`；
  - 逐项核实三个数据集的来源链接、revision 与开源协议，写入 `DATA_LICENSES.md`。

---

### 阶段 2：完善不确定性聚合器与“父置信度加权”双信号门控（本机 CPU）
- **文件**：`research/verifiable_rsi_v2/aggregators.py` + `tests/test_verifiable_rsi_v2.py`
- **背景**：我们在 `Qwen2.5-7B` 的 30 题预演中已经验证了两个关键现象（结果已提交在 `results/verifiable-rsi-v2-smoke/smoke_summary.json`）：
  1. 灾难性过拟合策略 `P2` 正确率跌到全场最差（`0.10`），但平均熵反而是全场最低（`0.118`，17/30 高置信度错误），导致朴素 `Mean-Entropy` 直接选错；
  2. 初版 `DualSignalGate` 按绝对熵变 $|\Delta H|$ 排序，容易被“父版本本来就答错的高熵噪声题”占满预算。
- **你需要实现并验证的核心改进**：
  - 保留并核验 `MeanScoreAggregator`（B1）、`MeanEntropyAggregator`（B2）、`RiskAwareAggregator`（B3：`Top-k CVaR(ΔH)` / `Worst-Domain(ΔH)` / `Mean(ΔH) + λ·Std(ΔH)`）；
  - 新增升级版 **父置信度加权双信号门控 `ParentWeightedDualGate`**：
    - 重点保护**父版本原本低熵确信**（$H^{\text{parent}}_i$ 小）的题，用相对熵暴涨 $\frac{\max(0, \Delta H_i)}{H^{\text{parent}}_i + \epsilon}$ + 低父熵自信变脸 $\mathbb{I}(d_i=1 \land \Delta H_i \le 0)\cdot \frac{1}{H^{\text{parent}}_i + \epsilon}$ 排序；
  - 在本机用 `results/verifiable-rsi-v2-smoke/smoke_rollouts.json` 和合成用例跑 `pytest`，验证退步召回率稳定反超同预算随机抽查 `RandomBudgetGate`。

---

### 阶段 3：`Meta-Llama-3-8B-Instruct` 跨模型主实验（GPU 核心独立实验）
直接参考 `research/verifiable_rsi_v2/local_logits_runner.py` 与 `smoke_study.py`，分两步执行：

1. **Step 3.1：30 题烟雾预演（约 5 分钟）**
   - 在与 Qwen 预演相同的 30 题（10 HotpotQA + 10 2Wiki + 10 GSM8K）上，用 `Meta-Llama-3-8B-Instruct` 跑通 4 个对照策略（`P0_base`、`P1_qa_shortcut_overfit`、`P2_qa_domain_overfit`、`P3_structured_general`，`max_new_tokens=256`）。
   - 核查 Llama-3-8B 上是否同样复现“答对题熵远低于答错题”以及“`P2` 平均熵极低却正确率崩盘（Confident Wrongness）”。
   - 产物：`results/llama3-8b-v2-smoke/{smoke_summary.json, smoke_rollouts.json}`。

2. **Step 3.2：正式三域全量主实验（在阶段 1 冻结的 1,080 题上执行）**
   - 加载统一候选池（我把 `Qwen2.5-7B` 演化过程中 Meta 生成的 **24–30 个候选策略快照** 提交到仓库，你直接在同一批候选上用 `Llama-3-8B` 做跨底座开发评估与选优，并独立跑 1 轮 Llama-3-8B 完整开发→最终选择闭环）：
     - **B0（No-RSI）**：初始固定 Task；
     - **B1（Mean-Score）**：按开发集平均 EM 选优；
     - **B2（Mean-Entropy）**：按开发集算术平均熵选优；
     - **B3（Risk-Aware Agg）**：按尾部风险聚合（CVaR / Worst-Domain / Mean+$\lambda$Std）选优；
     - **M（Ours-Full）**：父置信度加权双信号门控 + 离线反事实重放验证与修复（含固定 Meta vs 自改 Meta 两组）。
   - 严格先写入冻结的 `selection.before-final.json`，再统一评测 **3×200=600 道最终封存测试题**（建议在 `local_logits_runner.py` 基础上加小批量左填充 `batch_size=4~8` 加速，验证与单条推理 logits 数值误差 `<1e-3`）。
   - 产物：`results/llama3-8b-v2-main/`（配置、运行命令、日志、汇总 JSON）。

---

### 阶段 4：消融实验（明确分工！）+ 12 错误族机制套件 + 制表画图

#### 4.1 消融实验完整清单与明确分工（6 项全覆盖，满足课程硬指标）

| 消融编号 | 拆掉的模块（单因素隔离） | 谁来执行 | 具体怎么做 & 产出什么 |
|---|---|---|---|
| **消融 1：`A_agg_off`**<br>去非平均风险聚合 | 退化成 `Mean-Score` / `Mean-Entropy` | **同学 A 独立完成**（本机 0 GPU 成本） | 直接在 `Llama-3-8B` 和 `Qwen2.5-7B` 的 **24–30 个共享开发候选日志** 上离线重放 5 种聚合规则，比较所选版本在 600 道最终题上的平均 EM、**最差域 EM** 与退步数；附做超参敏感性扫描（$\alpha \in \{0.15,0.25,0.35\}$，$\lambda \in \{0.5,1.0,2.0\}$）。 |
| **消融 2：`A_dual_gate_off`**<br>去双信号门控拆解 | 拆成 4 个变体对比：<br>① 完整 `ParentWeightedDualGate`<br>② 仅熵暴涨（去掉低熵自信变脸）<br>③ 仅低熵变脸（去掉熵暴涨）<br>④ 同预算随机抽查 | **同学 A 独立完成**（本机 0 GPU 成本） | 在双模型全部候选 rollout 日志上，按不同抽查预算 $k \in \{5, 10, 15, 20, 30\}$ 离线计算退步召回率（Regression Recall）与误报率，画出 **预算–召回率消融曲线**。 |
| **消融 3：`A_intervention_off`**<br>去离线反事实回放 | 保留轨迹和解释，去掉控制器实际关规则重放 | **我跑模型生成（3 种子重复），同学 A 统一评测制表** | 在你构造的 12 族机制套件的 **6 个留出错误族（24 单元 × 3 次独立重复 = 72 评测单元，含 36 个有害正例 + 36 个正常/未触发负例）** 上同机会生成补丁，我把日志推到 GitHub，你统一评测误报率与新增退步数。 |
| **消融 4：`A_trace_off`**<br>去执行轨迹 | 只给问题、输出和分数，去掉中间规则/步骤轨迹 | **我跑模型生成（3 种子重复），同学 A 统一评测制表** | 同上，在 **72 个留出评测单元（36 正 / 36 负）** 上同机会生成，你统一评测定位 Precision/Recall 与修复成功率下降幅度。 |
| **消融 5：`A_meta_self_off`**<br>去 Meta 自身递归修改 | 锁死 Meta 策略源码（固定 Meta vs 自改 Meta） | **共同（复用 3 种子主实验数据，0 额外成本）** | 严格在相同数据池划分下，报告 **3 次独立运行（seeds 43/44/45）** 的“固定 Meta + 两道安检”与“自改 Meta + 两道安检”均值 ± 标准差及额外成本，由你统一出表。 |
| **消融 6：`A_zero_reg_off`**<br>去逐题零退步门槛 | 允许原对变错（只要开发集平均分上升即采用） | **同学 A 独立完成**（本机 0 GPU 成本） | 在 24–30 个共享候选池（× 120 跨三域开发题 = 3,600 配对样本/模型）上做零成本选择重放，精确统计放行了多少坏补丁、误拦了多少好补丁及最终净得分变化。 |

#### 4.2 12 错误族机制诊断套件（扩容至 48 单元 / 288 独特输入，本机 CPU）
- 交付：`research/mechanism_suite_v2/suite.json` + 离线校验与重放脚本 `scripts/run_offline_mechanism_ablation.py`
- 要求：**12 个错误族 × 4 条件（2 个不同有害变体 + 1 个有益修改 + 1 个未触发修改）= 48 个修改单元 × 每单元 6 个独特输入 = 288 个独特输入**；
- **严格按错误族切分（加大留出测试分母）**：学习 4 族（16 单元 / 96 输入）/ 开发 2 族（8 单元 / 48 输入）/ **留出测试 6 族（24 单元 / 144 输入，含 12 个有害 + 6 个有益 + 6 个未触发；搭配 3 次独立生成重复即 72 评测单元 / 36 正例）**；留出族覆盖“复合否定作用域”、“跨句指代绑定”、“数学单位/符号截断”、“多实体顺序敏感”、“数值小数舍入误伤”、“条件子句丢失”；事前运行父/子规则确认标签 100% 成立，并跑通零 API 的 Leave-one-out 反事实归因评测。

#### 4.3 论文统一制表、三张核心图 & 第 4.1–4.3 节（本机 CPU）
- 交付：`scripts/report_course_study.py` + 论文中文 LaTeX 第 4.1–4.3 节
- 一键读入 `Qwen2.5-7B` 和 `Llama-3-8B` 结果，输出：
  - **表 1**：双底座 × 三域（**600 题最终测试**）主结果 LaTeX 表（含各域 EM/F1、最差域 EM、逐题改善/退步数、配对 Bootstrap 95% CI、Token/延迟成本）；
  - **表 2**：6 项消融实验汇总 LaTeX 表；
  - **图 1（自信错觉象限图）**：Qwen2.5-7B & Llama-3-8B 双子图，横轴 $\Delta H$、纵轴 $\Delta\text{EM}$，高亮“低熵但原对变错”区；
  - **图 2（聚合器与双信号门控消融图）**：含不同预算 $k$ 下的退步召回曲线；
  - **图 3（算力–泛化帕累托图）**：累计在线成本 vs 跨任务最差域泛化分与零退步率。

---

## 四、每次同步进度时，请你直接按这 5 条给我汇报

1. **数据与许可进展**：3 个数据集各排除了多少历史曝光/重复题？`80+80+200`（合计 1,080 题，最终测试 600 题）的 `DATA_MANIFEST.json` 是否已冻结？三个数据集的开源协议分别是什么？
2. **`Llama-3-8B` 主实验数字**：30 题预演和 600 题最终测试上，各组（B0/B1/B2/B3/M）的三域 EM、最差域 EM 和退步数分别是多少？`Llama-3-8B` 上是否同样复现了“`P2` 平均熵最低但正确率崩盘”？
3. **消融实验进展**：你负责的 **消融 1（非平均聚合，24–30 候选重放）、消融 2（双信号门控 4 变体×多预算 $k$ 曲线）、消融 6（去零退步门槛）** 各自的关键对比数字是多少？（特别是 `ParentWeightedDualGate` 相比随机抽查的退步召回提升）
4. **机制套件与图表状态**：12 错误族（48 单元 / 288 独特输入，留出 6 族 = 24 单元 / 144 输入）去重后实际多少条、标签校验是否全通过？双模型主表、消融总表和三张高清 PDF 图能否一键无报错生成？
5. **卡点 & Git 信息**：遇到什么具体问题（如 Llama-3 EOS token/聊天模板、批推理精度校验、显存或数据解析问题）？最新分支名和 commit hash 是什么？
