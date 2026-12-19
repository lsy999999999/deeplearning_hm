# Overleaf 使用说明

1. 打开 Overleaf → New Project → Upload Project，选择 `rsi-overleaf.zip`。
2. 右上角 Menu → Compiler → 选择 **XeLaTeX**（不是 pdfLaTeX）。
3. 点击 Recompile。首次编译约 20–40 秒。

如果中文显示为空白：Menu → Compiler 仍选 XeLaTeX；若仍异常，把第一行
`\documentclass[UTF8,a4paper,11pt]{ctexart}` 改成
`\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}` 再编译。

注意：
- 红色【待补】是主表占位，不是成绩；A 组数据合入后替换。
- 队员姓名、摘要/引言/图需要人工审阅修改，课程硬要求。
- 参考文献已内置为 `thebibliography`，不需要上传 .bib，也不需要 BibTeX。
