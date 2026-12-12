# 2026-12-09 实验报告交付说明

本目录包含 E0 主实验与 A1--A6 消融实验的两份独立中文 LaTeX 实验报告、配图、编译产物及只读证据索引。所有数值、统计区间、用量回执与审计结论均严格核对自只读证据目录 `evidence/`，未对实验结果、补丁或日志做任何修饰或替换。按逐文件 Git 提交校验结果（`source_commit_verification.json`），14 份主实验公开证据对应仓库提交 `6267671`，16 份消融公开证据对应仓库提交 `275f350`；`evidence/source_manifest.json` 中的 `repository_base` 仅记录报告工作区建立时的初始基准，不代表消融文件的发表提交。

## 1. 交付产物

| 类别 | 文件路径 | 说明 |
|---|---|---|
| 主实验报告源码 | `main/report.tex` | ElegantPaper 中文双栏模板，完整覆盖 E0 主实验（表 A 同候选池选择与表 B 真实 Meta 分支） |
| 主实验报告 PDF | `main/report.pdf` | XeLaTeX 连续编译两遍生成（6 页，零错误，零未定义引用，零 Overfull 溢出） |
| 主实验配图 | `main/figures/fig1_main_comparison.pdf` | 600 题最终集宏平均/最差域 EM 对比与 B1/B2 逐种子改善/退步/熵不升退步分布 |
| 主实验配图 | `main/figures/fig2_bootstrap_and_preflight.pdf` | 相对 B0 分层配对 Bootstrap 95% 区间与开跑前 24 题批推理等价性预检 |
| 消融报告源码 | `ablations/report.tex` | ElegantPaper 中文双栏模板，逐项覆盖 A1--A6（区分同日志离线重放与构造机制对照） |
| 消融报告 PDF | `ablations/report.pdf` | XeLaTeX 连续编译两遍生成（6 页，零错误，零未定义引用，零 Overfull 溢出） |
| 消融配图 | `ablations/figures/fig1_a2_gate_curves.pdf` | A2 门控预算--召回曲线与单信号触发饱和分析（$\varepsilon=0.05$） |
| 消融配图 | `ablations/figures/fig2_a6_and_mechanism.pdf` | A6 接纳重放放行边界与 A3/A4 留出 6 族逐族隐藏有害恢复率 |
| 证据清单（只读） | `evidence/source_manifest.json` | 30 份只读输入证据的原始路径与 SHA256 校验值 |
| 提交核验记录 | `source_commit_verification.json` | 30 份只读输入证据逐项对应 Git 提交（主实验 `6267671` / 消融 `275f350`）的 SHA256 匹配核验 |

## 2. 证据来源索引（只读）

- **事前实验设计**：`evidence/FOLLOWUP_EXPERIMENT_PLAN.md`
- **主实验证据**（`evidence/main/`，对应提交 `6267671`）：
  - 完成标记与配置：`COMPLETED.json`、`run_config.json`、`REPORT_CN.md`
  - 汇总与统计：`main_results.csv`、`summary_aggregate.json`、`summary_tables.json`、`paired_bootstrap.json`、`uncertainty_summary.json`
  - 预检与用量：`preflight/environment.json`、`preflight/batch_equivalence.json`、`usage_receipt.json`、`total_usage_receipt.json`
  - 审计：`delivery_audit.json`、`independent_audit.json`
- **消融实验证据**（`evidence/ablations/`，对应提交 `275f350`）：
  - 总览与同日志重放（A1/A2/A5/A6）：`REPORT_CN.md`、`log_replay/REPORT_CN.md`、`SUMMARY.json`、`A1_aggregation.json`、`A2_gate_summary.json`、`A5_meta.json`、`A6_acceptance.json`、`validation.json`
  - 构造机制实验（A3/A4）：`mechanism/protocol.json`、`summary.json`、`family_summary.json`、`family_cluster_bootstrap.json`、`usage_receipts.json`、`independent_audit.json`、`test_COMPLETED.json`、`validation.json`

## 3. 复现编译命令

在当前仓库根目录下运行（依赖 `/Library/TeX/texbin/xelatex`、`elegantpaper.cls` 与系统中文字体）：

```bash
# 编译主实验报告（连续两遍以确保交叉引用稳定）
cd docs/experiment-reports/2026-12-09/main
/Library/TeX/texbin/xelatex -interaction=nonstopmode -halt-on-error report.tex
/Library/TeX/texbin/xelatex -interaction=nonstopmode -halt-on-error report.tex

# 编译消融实验报告（连续两遍以确保交叉引用稳定）
cd ../ablations
/Library/TeX/texbin/xelatex -interaction=nonstopmode -halt-on-error report.tex
/Library/TeX/texbin/xelatex -interaction=nonstopmode -halt-on-error report.tex
```

如需检查 PDF 渲染效果，可使用 Poppler 的 `pdftoppm` 转为 PNG 页面查看：

```bash
pdftoppm -png -r 150 docs/experiment-reports/2026-12-09/main/report.pdf /tmp/main_page
pdftoppm -png -r 150 docs/experiment-reports/2026-12-09/ablations/report.pdf /tmp/ablations_page
```

## 4. 关键局限与边界摘要

1. **主实验未观察到完整方法增益与 Meta 自改收益**：`Full-selector`、`B3`、`M(fixed)`、`M(self)` 在全部三个种子上均退回初始策略 `seed_task`（三域宏平均 EM `62.50%`，最差域 `45.50%`）；3 次 Meta 自改晋级 `0/3`（含种子 43 影子调用触及 3,000 tokens 截断失败）。保守退回的零退步系平凡结果，不可作为门控优越的独立证明。
2. **候选口径与数据统计边界**：主实验共有 28 次主 Task 尝试、18 次进入完整开发集评估的候选机会、15 份精确源码去重策略，三者口径不同；1,080 题正式题库系固定种子 `20261202`、`buffer_size=2048` 的流式打乱切分，非全量基准均匀随机抽样；3 个运行种子共享同一 600 题最终测试集，不能视作 1,800 道独立题目；防泄漏仅保证本轮隔离，不证明基础模型预训练未见过公开题。
3. **同日志离线重放边界（A1/A2/A5/A6）**：均为主实验后离线分析，新增模型调用为 0；18 次候选机会存在跨种子/重复补丁依赖；A1 全部 135 组配置合格候选为 0，不能声称任一聚合器胜出；A2 属于同日志描述性重放，未做独立样本显著性检验，且仅反映无标签选题阶段的检出效率，不直接等同端到端安全性提升；A6 固定候选重放不模拟改变门槛后的长期演化，且 `score_only`（放行 11 次）不等同于单因素 A6（放行 6 次）。
4. **构造机制实验边界（A3/A4）**：基于固定草稿、无新增 Qwen 推理；隐藏输入仅更换实体与数值、保留模板，仅衡量模板内迁移而非全新语义泛化；`temperature=0` 的 3 次独立请求是重复调用，非 3 次独立训练；`Full` 与 `A3` 持平（均 100%）体现构造套件天花板效应，不能证明反事实干预一般无用；`Full` 相对 `A4` 隐藏总体准确率差值 `+1.39` 百分点在 6 族聚类 Bootstrap 下 95% 区间为 `[0.00, 4.17]` 百分点（包含零），不能宣称显著优势。
5. **成本与审计边界**：所有 API 请求均记录精确 token 数与延迟，但未直接测量供应商账单货币费用（不写成零）；独立审计全部通过仅保证流程合规与数据真实，不等于证明算法有效。

## 5. agy 独立撰写与核查流程

两份实验报告（`main/report.tex`、`ablations/report.tex`）及本说明文件的最终文字均由用户指定的 Antigravity CLI `agy` 基于只读证据独立撰写与修订定稿。根 Agent 负责整理原始证据、逐项核对提交哈希与统计口径，并将核查发现的问题反馈给 `agy`，不直接改写报告正文。在 `agy` 最终修订定稿后，两份报告均连续执行两遍 XeLaTeX 编译并渲染核查版面。
