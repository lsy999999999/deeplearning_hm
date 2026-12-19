# 课程论文工程（report/）

中文 LaTeX 报告，使用 XeLaTeX + ctex 编译。

## 编译

```bash
cd report
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

Windows 可直接运行 `build.bat`，或 `make`（需要 make）。
当前状态：17 页，0 个未定义引用，0 个 overfull box。

## 结构

```
report/
├── main.tex                 # 主文件（摘要、章节、参考文献）
├── references.bib           # 24 条已核对文献
├── Makefile / build.bat     # 编译脚本
├── sections/
│   ├── 01_intro.tex         # 第 1 章 引言
│   ├── 02_related.tex       # 第 2 章 相关工作（两大类）
│   ├── 03_method.tex        # 第 3 章 方法 + 算法 + 主流程图
│   ├── 04_experiments.tex   # 第 4 章 数据、基线、主结果、消融、案例分析
│   ├── 05_conclusion.tex    # 第 5 章 结论与展望
│   └── 06_appendix.tex      # 附录 A-E
├── figures/
│   ├── flow_main.tex        # TikZ 矢量主流程图
│   └── related_flow.tex     # 现有流程与本文流程对比图
└── defense/
    ├── defense_skeleton.pptx
    └── flow_main.pptx       # 可编辑流程图初版
```

## 章节状态

| 章节 | 负责 | 状态 |
|---|---|---|
| 摘要 | B（AI 初稿）+ 全员审阅 | 初稿；数字为主实验前证据 |
| 1 引言 | B | 初稿，待人工修改 |
| 2 相关工作 | B | 初稿，两大类，24 条文献已核对 |
| 3 方法 | B + A 复核 | 初稿，公式与门控按实现写 |
| 4.1--4.3 | A | 数据、基线、主表骨架，数字【待补】 |
| 4.4 消融 | A | 聚合与门控消融，门控结果已填 |
| 4.5 案例分析 | B | 彩色案例总表 + 三段分析，细节在附录 C |
| 5 结论 | B | 方法总结与展望，按指导去掉局限段 |
| 附录 | B + 全员 | AI 使用、分工、证据、命令、许可 |

## 证据边界

- 第 4.5 节与附录 C 的所有数字来自 `results/` 下的真实结果目录，逐条对照 `REPORT_CN.md`、`summary.json` 与 `RSI_ITERATIONS.md`。
- 三域主表尚未运行，表中使用红色【待补】占位；不要把占位当成绩。
- 附录 C.5 的“低熵自信错误被门控拦截并修复”案例尚未产生真实样本，明确留空。

## 编译依赖

TeX Live 2024（或 MiKTeX）+ ctex、tikz、booktabs、tabularx、algorithmicx、seqsplit、hyperref。
本机验证环境：TeX Live 2024，Windows 11，xelatex 退出码 0。

## Overleaf 单文件版

`report/overleaf/rsi-overleaf.zip` 是自包含版本：所有章节、TikZ 图与参考文献都内联在一个 `main.tex` 中，
不需要上传 `.bib`，也不需要 BibTeX。Overleaf → New Project → Upload Project → 选 zip；
Menu → Compiler → **XeLaTeX**。本机已验证 17 页、0 未定义引用、0 overfull。
