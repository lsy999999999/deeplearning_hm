# AI 使用说明

本文件按课程第 9 页要求记录“工具 + 模块 + 用途 + 验证方式”，并列出未采纳的 AI 建议及原因。
记录范围是本次课程大作业（论文、实验与代码），不是整个项目的全部历史。

## 1. 关键案例

### 案例 1：Meta 改错目标文件（未采纳）

- **工具**：DeepSeek-V4-Flash（实验模型）+ Codex（实验控制器）
- **模块**：Meta 自改（`runtime/repair_policy.py`）与 Task 补丁生成
- **用途**：让模型在 self 模式修改自己的策略源码，再生成 Task 补丁
- **实际发生**：模型在 self 模式返回了 Task 正则修改，改错文件；控制器还曾把原代码已使用的 `getattr` 误判为新引入操作，拒绝了合法补丁
- **验证方式**：控制器检查文件范围与 AST；恢复阶段补充文件范围后重新生成
- **处理**：拒绝写入错误文件，保留原文件；修正控制器对继承名称的检查后重试
- **证据**：`results/meta-self-repair-20261129/`、`results/meta-self-repair-20261129-recovery/`

### 案例 2：声称截断但输入不符（未采纳）

- **工具**：DeepSeek-V4-Flash
- **模块**：自然候选诊断
- **用途**：让 Meta 解释 `Chuck Schumer defeated Al D'Amato.` 被截成 `Chuck Schumer` 的原因
- **实际发生**：控制器重放保存的候选输入，发现规则执行前的输入已经是 `Chuck Schumer`，与 Meta 声明不符
- **验证方式**：逐条重放保存的候选规则输入，核对声明所指的输入与实际输入
- **处理**：拒绝该诊断请求；本批合法 Meta 请求数为 0
- **证据**：`README.md` 第 1.2 节、`results/continuous-diagnosis-20261128/`

### 案例 3：自改 Meta 弱于固定 Meta（未晋级）

- **工具**：DeepSeek-V4-Flash
- **模块**：Meta 自改 + Task 修复
- **用途**：在同一 Task 起点、同一证据、同一次修复机会下，比较固定 Meta 与自改 Meta
- **实际结果**：学习 41 条上固定组 29/41、自改组 28/41；新检查 32 条上固定组 20/32、自改组 16/32；两组均新增 2 条退步
- **验证方式**：配对评估、同一证据与反馈、独立 Meta 探针、零 API 重放
- **处理**：`meta_promoted_on_learning=false`，不把自改 Meta 作为默认策略
- **证据**：`results/meta-role-repair-20261129/`

### 案例 4：文献元数据核验（修正未采纳的引用）

- **工具**：Claude Code + arXiv API（`export.arxiv.org`）
- **模块**：相关工作与 `report/references.bib`
- **用途**：核对 Dream-RSI、RRSI、Meta-Harness、STOP、DGM、Hyperagents 等文献的真实标题、作者、年份与 arXiv ID
- **实际发生**：初稿把 FlashRSI 当作独立论文引用；核对后发现只有代码仓库与项目页，最终改为 `@misc` 代码引用。Dream-RSI（arXiv:2609.14858）与其项目计划中给出的一致，予以保留
- **验证方式**：逐条查询 arXiv API，核对返回的 title/author/published；会议信息按正式发表记录填写
- **证据**：`report/references.bib` 顶部注释；arXiv 查询结果未随仓库提交，可在 `https://export.arxiv.org/api/query?id_list=<id>` 复现

## 2. 论文与代码中的 AI 辅助

- **LaTeX 工程**：目录结构、`main.tex`、表格与 TikZ 主流程图由 AI 生成初版；引言、摘要与图按要求仍需人工逐段审阅、修改后再定稿。
- **审计脚本**：`scripts/audit_course_study.py` 与 `tests/test_audit_course_study.py` 由 AI 起草；验证方式是本机 `pytest` 5 项通过，并在真实仓库上运行得到 PASS/SKIP 列表（见 README）。
- **数字核对**：论文第 4.5 节与附录 C 的每个数字均对照 `results/*/REPORT_CN.md`、`summary.json` 与 `RSI_ITERATIONS.md` 逐条核对；没有用计划数字替代实测结果。
- **未采纳的 AI 建议**：除上述案例 1--4 外，AI 曾建议在缺少真实低熵错误样本时用受控单元“模拟”第四个成功案例，已被拒绝；附录 C.5 保留为空缺并标注待补。

## 3. 按导师意见修改时未采纳的 AI 建议

- AI 初稿在相关工作里放了一张四列对比表，导师认为相关工作应当用两大类叙述、不需要表，已删除该表并把差异写进最后一段。
- AI 初稿在结论里用一整段列了四条局限，导师要求结论只总结方法与展望、不写局限，已删除局限段，把边界说明移到实验与附录。
- AI 初稿在方法里比较四类聚合策略，导师认为这属于消融，已把对比表移到第 4.4 节消融。

## 4. 人工审阅要求

课程要求“引言、摘要与图均需人看、人改”。当前交付状态：

- 摘要与引言：AI 初稿已完成，**待队员逐段审阅、改写与签字确认**；
- 主流程图：AI 生成 TikZ 矢量初版与可编辑 PPT（`report/defense/flow_main.pptx`），**待人工在 PPT 中调整后导出最终 PDF**；
- 论文其他章节：方法与误差分析已按真实证据写完，**待 A 组补入主表数字后统一复核**。

签字确认前，不应把本文件当作“人工审阅已完成”的证明。
