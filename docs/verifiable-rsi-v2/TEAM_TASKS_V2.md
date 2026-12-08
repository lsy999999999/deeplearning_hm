# RSI 科研与课程大作业协同故事线及分工任务书（V2）

> **目标**：以“面向可验证递归自改进（RSI）的风险敏感不确定性聚合与离线反事实重放”作为核心科研主线，同步全维度满足《深度学习》课程大作业全部提交与评分要求。

---

## 一、核心 Idea 与论文四幕故事线

### 一句话主旨
在递归自改进（RSI）中，我们发现仅依赖多任务平均分或平均熵都会放行“单域过拟合”和“高置信度错误（Confident Wrongness）”；为此，我们提出将 Task Agent 末层 logits 熵的**风险敏感多任务聚合（Risk-Aware Aggregation）**与**双信号门控的离线反事实重放模拟器（Offline Counterfactual Replay）**相结合的采用前验证机制，在极低在线开销下显著压低静默退步并守住跨任务泛化。

### 论文四幕结构
1. **第一幕（问题与动机 — 引言 & 相关工作）**：
   - 现有代码/策略级 RSI（如 Meta-Harness）依赖高开销在线 rollout 和平均分选优；`Dream-RSI`（arXiv:2609.14858）提出用历史执行树做离线 Replay Simulator 降低探索成本，但**只看历史平均分仍会掩盖静默退步和单域过拟合**（真实 FlashRSI 上游案例：验证总分上升 79.67%→83.33%，但第 3 个候选的 `who` 截断规则静默改坏双人主演题）。
2. **第二幕（核心科学发现 — 熵的双刃剑效应）**：
   - 由 Task Agent 末层 logits 直接返回每个任务的精确 token entropy $e_i$ 作为细粒度内部不确定性信号后，我们实证揭示**多任务熵不能简单算术平均**：
     - **提前预警**：在 0/1 准确率尚未下降时，坏修改已使部分任务熵暴涨百倍（平均会稀释尾部风险）；
     - **低熵盲目自信（Confident Wrongness）**：单纯最小化平均熵会诱导 Meta Agent 走脆弱捷径（如强制截断），导致输出熵反而大幅下降、却高置信度答错。
3. **第三幕（方法设计 — 风险聚合 + 双信号门控离线重放）**：
   - **风险敏感多任务聚合**：对比 `Mean-Score`、`Mean-Entropy` 与非平均聚合器（$\text{CVaR}_\alpha(\Delta e)$、Worst-Domain、$\text{Mean}(\Delta e)+\lambda\text{Std}(\Delta e)$），防止单域偏科。
   - **双信号门控离线反事实重放**：无标签条件下同时捕获“尾部熵暴涨（$\Delta e_i > \tau$）”与“低熵输出分歧（$d_i=1 \land \Delta e_i \le 0$）”，仅对高风险切片在冻结历史轨迹上零成本执行反事实开关验证，发现坏修改即携证据打回 Meta 修正，实现采用前拦截。
4. **第四幕（实证与算力–泛化权衡 — 实验 & 反思）**：
   - 在 **HotpotQA + 2WikiMultiHopQA + GSM8K** 三个公开数据集（跨多跳问答与数学推理）及跨模型底座上，对比 5 组基线 + 单因素消融 + 失败案例，画出 **总在线成本 vs 跨任务泛化/最差域准确率** 的帕累托前沿，并诚实剖析自改 Meta 相对固定 Meta 的边际收益与边界。

---

## 二、发给【同学 A】的任务书（纯本机可独立运行版）

> **你的模块定位**：负责整个项目的 **“三域公开数据基准 + 多任务不确定性聚合核心模块 + 8 错误族机制评测套件 + 离线消融重放与论文核心制表画图”**。
>
> **全部工作均可在你自己电脑本机（CPU）直接开发、测试和运行**，不需要远程 GPU 服务器；请建独立 Git 分支 `feat/data-agg-eval`，通过 GitHub PR 同步代码与结果（保留清晰 commit 记录用于课程 3 人分工核验）。

### 你要交付的 4 项具体产出（按优先级）

1. **【最优先】三域公开数据集固定划分、曝光排除与许可证核验（纯本机运行）**
   - 交付文件：
     - `scripts/prepare_course_benchmarks.py`
     - `configs/study_v2/DATA_MANIFEST.json`、`configs/study_v2/EXPOSURE_LEDGER.json`
     - `DATA_LICENSES.md`
   - 具体要求：
     - 覆盖三个公开数据集：**HotpotQA**（显式用 `distractor` 配置，保留 `bridge/comparison` 题型标签）、**2WikiMultiHopQA**（`default` 配置，保留题型标签）、**GSM8K**（数学推理，用于检测 QA 自改导致的跨领域过拟合/负迁移）。
     - 固定采样种子 `20261202`，每个数据集划分：`学习 24 题（Task 16 + Meta 探针 8） + 开发 24 题（Task 选择 12 + Meta 审计 12） + 最终测试 40 题`。
     - 扫描仓库 `results/` 下全部历史运行记录，排除历史已曝光题目及跨数据集重复题；将最终测试集参考答案单独封存。
     - 逐一核实三个数据集的原始出处、HuggingFace revision 与开源协议，写入 `DATA_LICENSES.md`。

2. **多任务不确定性聚合与双信号门控核心模块（纯 Python，本机 pytest 验证）**
   - 交付文件：
     - `research/verifiable_rsi_v2/aggregators.py`（或与我对齐后的统一模块路径）
     - `tests/test_uncertainty_aggregators.py`
   - 具体要求：
     - 围绕统一的每题评测日志 JSON（包含 `task_id, domain, subtask, parent_em, cand_em, parent_entropy, cand_entropy, delta_entropy, pred_changed`），实现并验证 4 类选择/门控策略：
       1. `MeanScoreAggregator`（传统平均分选优基线）；
       2. `MeanEntropyAggregator`（朴素算术平均熵基线）；
       3. `RiskAwareAggregator`（实现 `Top-k CVaR(ΔH)`、`Worst-Domain`、`Mean(ΔH) + λ·Std(ΔH)` 三种非平均聚合）；
       4. `DualSignalGate`（无标签高风险切片筛选器：同时捕获 **尾部熵暴涨 $\Delta H_i > \tau$** 与 **低熵输出分歧 $d_i=1 \land \Delta H_i \le 0$**）以及**同预算随机抽查基线 `RandomBudgetGate`**。
     - 在本机上用合成极端场景 + 仓库已有历史轨迹/共享 rollout 日志跑通完整离线模拟对比，验证超参敏感性（如 $\alpha \in \{0.15, 0.25, 0.35\}$、$\lambda \in \{0.5, 1.0, 2.0\}$、不同验证预算 $k$）。

3. **8 错误族机制评测套件 + 本机零 API 离线重放消融（纯本机运行）**
   - 交付文件：
     - `research/mechanism_suite_v2/suite.json`
     - `scripts/run_offline_mechanism_ablation.py`
   - 具体要求：
     - 构造 8 个错误族 × 3 种条件（有害、有益、未触发）× 每单元 4 个独特输入（共约 96 个独特输入），**严格按错误族切分学习（4 族）/ 开发（2 族）/ 留出测试（2 族，如“复合否定作用域”和“跨句指代绑定”）**，绝不把同模板换人名拆到训练集和测试集。
     - 写本机校验脚本，事前执行父/子规则确认“有害/有益/未触发”标签 100% 成立。
     - 在本机跑通**零 API 离线消融重放**：`去掉逐题退步门槛（A_gate_off）`、`双信号门控 vs 同预算随机抽查`、`Leave-one-out 反事实归因 Precision/Recall`。

4. **全自动统计、LaTeX 制表与论文三张核心图脚本 + 论文第 4.1–4.3 节（纯本机运行）**
   - 交付文件：`scripts/report_course_study.py` + 论文第 4.1–4.3 节文字与表格
   - 具体要求：
     - 读取实验 rollout 日志 JSON（开发期先用小规模样例 JSON 调通，正式实验日志合入仓库后一键重跑），自动输出：
       - **主结果 LaTeX 表**（3 域 EM/F1、最差域准确率、逐题改善/退步数、配对 Bootstrap 置信区间、Token/延迟成本）；
       - **图 1（自信错觉象限图）**：横轴 $\Delta H$、纵轴 $\Delta\text{EM}$，高亮“$\Delta H \le 0$ 但原对变错”的盲目自信区；
       - **图 2（聚合策略对比图）**：对比 Mean-Score / Mean-Entropy / CVaR / Mean+$\lambda$Std / Dual-Signal Gate；
       - **图 3（成本–泛化帕累托图）**：横轴总在线成本、纵轴跨任务泛化与零退步率。
     - 撰写论文第 4.1–4.3 节（数据集与防泄漏设计、基线与聚合公式定义、主表与消融表量化解读）。

### 【同学 A 每次同步必须向我汇报的 5 件事】
1. **数据洁净与许可**：3 个数据集各排除了多少历史曝光题/重复题？40 道最终题确认零泄漏吗？三个数据集的开源许可证分别是什么？
2. **数据与日志接口对齐**：`DATA_MANIFEST.json` 和聚合器读写的 JSON 字段格式是否定稿？（先发我 10 行样例对齐，保证全组脚本零冲突）
3. **机制套件与离线消融实测**：8 个错误族分别是什么？实际独特输入数是多少？本机离线重放中，“双信号门控 vs 同预算随机抽查”和“去退步门槛”的数字结果怎样？
4. **聚合器与核心图状态**：本机 `pytest` 过了多少项？用样例日志能否一键生成无报错的 LaTeX 表格和三张高清 PDF 图？
5. **卡点 & Git 同步**：当前卡在什么问题？最新分支名与 commit hash 是什么？

---

## 三、发给【同学 B】的任务书（LaTeX 论文工程 + 前沿文献 + 深度误差分析 & 复现审计）

> **你的模块定位**：负责整个项目的 **“中文 LaTeX 论文架构 + 12–15 篇前沿文献核实与对比 + 真实失败案例深度剖析 + 可复现审计脚本与 AI 使用披露 + 答辩 PPT”**。
>
> **全部工作 0 GPU 需求，基于仓库已有日志今天即可开工**；请建独立 Git 分支 `feat/paper-lit-audit`，通过 GitHub PR 提交（保留脚本与论文 commit 记录）。

### 你要交付的 4 项具体产出

1. **中文 LaTeX 论文工程**：`report/main.tex`、`report/references.bib`、`report/Makefile`，按课程第 8 页结构（摘要、引言、相关工作、方法、实验、结论、附录）确保 XeLaTeX/ctex 一次编译出干净 PDF。
2. **12–15 篇真实文献核实与写作（第 1–2 章）**：
   - 涵盖 4 条脉络：① Agent 自改进与离线模拟器（**`Dream-RSI (arXiv:2609.14858)`**、FlashRSI / Meta-Harness、DSPy、ProTeGi、GEPA）；② 自纠错与外部验证（ReAct、Reflexion、Self-Refine、CRITIC、Self-Debug、Huang et al. *LLMs Cannot Self-Correct Reasoning Yet*）；③ LLM 不确定性、熵与校准（Semantic Entropy、Overconfidence/Calibration 代表作）；④ 基准数据集（HotpotQA、2WikiMultiHopQA、GSM8K）。
   - 必须核实真实作者、年份、会议/arXiv ID（不编造），并制作一张**《相关工作差异对比表》**。
3. **深度误差分析（第 4.4 节）+ 系统主流程图（第 3 章）**：
   - 从仓库已有真实结果（`results/upstream-diagnosis-20261129/`、`results/meta-self-repair-20261129-refinement/`、`results/meta-role-repair-20261129/`、`results/fixed-meta-diagnosis-20261128/`）整理 3 个真实失败案例 + 1 个成功对照（等新实验出来再补 1 个“低熵盲目自信被拦截”案例），按 **“原题与上下文 → 代码 diff → 执行轨迹/熵变 → 根因分类 → 适用边界”** 五段式撰写；绘制高清矢量系统主流程图。
4. **复现审计脚本 + `AI_USAGE.md` + 答辩材料**：
   - 编写 `scripts/audit_course_study.py`：自动核查测试集隔离、随机种子/配置/依赖锁定、README 一键复现命令校验；
   - 基于 `results/RSI_ITERATIONS.md` 撰写 `AI_USAGE.md`（至少 3 个关键案例 + 未采纳的 AI 建议及原因）；
   - 搭建答辩 PPT 骨架与 `TEAM_CONTRIBUTIONS.md` 模板。

### 【同学 B 每次同步必须向我汇报的 5 件事】
1. **LaTeX 与章节进度**：`report/main.tex` 能否无报错编译？第 1、2 章和第 4.4 节完成度分别是多少？
2. **文献核实与差异口径**：已核实真实 BibTeX 的文献有哪几篇？`Dream-RSI` 和我们方法的核心差异在对比表里怎么表述？
3. **方法理解对齐**：画主流程图和写引言时，对“末层 logits 熵、尾部风险聚合、低熵分歧门控、离线反事实重放”的衔接有没有任何不清楚的地方？
4. **案例核对与合规缺口**：3 个失败案例的原始路径、代码 diff 与数字是否全部核对无误？对照课程第 7–10 页提交清单还缺哪一项？
5. **审计脚本 & Git 同步**：`audit_course_study.py` 已实现哪几项自动检查？最新分支名、commit hash 和编译出的 PDF 预览路径是什么？
