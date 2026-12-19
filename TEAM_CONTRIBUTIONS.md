# 队员分工与可核验贡献

本文件按课程第 9--10 页要求列出成员、负责模块、主要文件与 Git 提交。
姓名与贡献必须由队员本人确认；本文档不代替 `git log`，提交归属以实际记录为准。

## 1. 成员与模块

| 成员 | 角色 | 负责模块 | 主要文件 |
|---|---|---|---|
| 成员 A（待确认姓名） | 数据与聚合 | 三域数据固定划分、曝光排除与许可；不确定性聚合与双信号门控；8 错误族机制套件；离线消融；主表、三张图与第 4.1--4.3 节 | `scripts/prepare_course_benchmarks.py`、`research/verifiable_rsi_v2/aggregators.py`、`research/mechanism_suite_v2/suite.json`、`scripts/run_offline_mechanism_ablation.py`、`scripts/report_course_study.py`、`tests/test_uncertainty_aggregators.py` |
| 成员 B（待确认姓名） | 论文与审计 | 中文 LaTeX 工程、文献核实、引言与相关工作、误差分析案例、复现审计、AI 使用说明与答辩材料 | `report/`、`scripts/audit_course_study.py`、`tests/test_audit_course_study.py`、`AI_USAGE.md`、`TEAM_CONTRIBUTIONS.md` |
| 成员 C（待确认姓名） | 主实验与运维 | 主实验运行（B0--B3、M-fixed、M-self）、Meta 对照、服务器同步与证据审计 | `scripts/run_course_study.py`（规划）、`results/course-study-20261202/`（正式运行）、服务器审计记录 |

三人共同负责：研究问题、方法设计、代码审查、误差分析与报告答辩。按课程要求，三人均需理解核心方法，不能只负责 PPT 或报告。

## 2. 分支与提交

- 成员 A：分支 `feat/data-agg-eval`（按分工文档）
- 成员 B：分支 `feat/paper-lit-audit`（本分支）
- 成员 C：主实验分支（按实际运行记录）

本分支（`feat/paper-lit-audit`）的提交清单：

```
254759d docs: 增加 AI 使用说明与队员分工记录
2132392 feat(audit): 增加零 API 课程复现审计与单元测试
1ec7ffa docs(report): 建立中文课程论文工程、主流程图与真实案例误差分析
```

对应 PR：`https://github.com/lsy999999999/deeplearning_hm/pull/1`（从 `SherryWang2005` fork 提交，因该账号对上游无写权限）。
后续队员补充主表数字时，应在新提交中保留这三个提交作为 B 模块的独立贡献记录。

## 3. B 模块的交付清单

| 交付 | 路径 | 状态 |
|---|---|---|
| 中文 LaTeX 主文件 | `report/main.tex` | 已完成，XeLaTeX 编译无报错 |
| 参考文献 | `report/references.bib` | 24 条，均经 arXiv API 或正式出版记录核对 |
| 编译脚本 | `report/Makefile`、`report/build.bat` | 已完成 |
| 引言 | `report/sections/01_intro.tex` | 初稿完成，待人工审阅 |
| 相关工作 | `report/sections/02_related.tex` | 初稿完成，两大类叙述 |
| 方法章与主流程图 | `report/sections/03_method.tex`、`report/figures/flow_main.tex`、`report/figures/related_flow.tex` | 初稿完成，图待人工在 PPT 中调整 |
| 案例分析 | `report/sections/04_experiments.tex` 第 4.5 节 + 附录 C | 彩色总表 + 三段分析，细节在附录，数字逐条核对 |
| 结论 | `report/sections/05_conclusion.tex` | 初稿完成 |
| 附录 | `report/sections/06_appendix.tex` | AI 使用、分工、补充结果、运行命令、数据许可 |
| 复现审计 | `scripts/audit_course_study.py` + `tests/test_audit_course_study.py` | 5 项 pytest 通过 |
| AI 使用说明 | `AI_USAGE.md` | 已完成 |
| 答辩 PPT 骨架 | `report/defense/defense_skeleton.pptx` | 已生成，待人工填充 |

## 4. 声明

- 本分支中的论文文字与图由 AI 生成初版，队员需逐段审阅、修改并确认后才算完成课程要求。
- 第 4.5 节与附录 C 只使用仓库中已保存的真实实验证据；未执行的实验以【待补】标注，没有用计划数字替代。
- 成员姓名、实际 Git 提交与最终 PDF 预览需在提交后补齐；未补齐前，本文档只是工作记录，不是最终分工证明。
