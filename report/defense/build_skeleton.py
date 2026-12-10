"""Generate an editable defense deck and an editable flow-figure deck.

Everything is built from native PowerPoint shapes so the team can edit it
without redrawing.  Run:  python report/defense/build_skeleton.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Cm, Pt

FONT = "Microsoft YaHei"
INK = RGBColor(0x1F, 0x24, 0x28)
MUTED = RGBColor(0x5B, 0x66, 0x70)
BLUE = RGBColor(0x2F, 0x55, 0x7A)
GREEN = RGBColor(0x3F, 0x6B, 0x4F)
ORANGE = RGBColor(0x8A, 0x5A, 0x2B)
RED = RGBColor(0x8A, 0x3B, 0x3B)
LIGHT = RGBColor(0xF4, 0xF6, 0xF7)


def _textbox(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    lines = text.split("\n")
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        run = paragraph.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def _rect(slide, x, y, w, h, fill, line, text="", size=12, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    node = slide.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    node.fill.solid()
    node.fill.fore_color.rgb = fill
    node.line.color.rgb = line
    node.line.width = Pt(1)
    if text:
        frame = node.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        paragraph = frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.CENTER
        run = paragraph.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = INK
    return node


def _arrow(slide, x1, y1, x2, y2, color=MUTED, dashed=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(1)
    if dashed:
        conn.line.dash_style = 3  # dash
    return conn


def _new_slide(prs, title, kicker=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if kicker:
        _textbox(slide, 1.2, 0.8, 8, 0.7, kicker, size=12, color=MUTED)
    _textbox(slide, 1.2, 1.4, 12, 1.0, title, size=28, bold=True, color=INK)
    return slide


def _bullets(slide, x, y, w, h, items, size=16):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, item in enumerate(items):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(8)
        run = paragraph.add_run()
        run.text = "• " + item
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = INK
    return box


def build_defense(out: Path):
    prs = Presentation()
    prs.slide_width = Cm(33.87)
    prs.slide_height = Cm(19.05)

    # 1 cover
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _textbox(slide, 2.4, 5.2, 28, 2.2, "面向可验证 RSI 的风险敏感不确定性聚合\n与离线反事实重放",
             size=36, bold=True, color=INK)
    _textbox(slide, 2.4, 8.4, 28, 1.2, "深度学习课程大作业 · 成员 A / B / C", size=18, color=MUTED)
    _textbox(slide, 2.4, 9.4, 28, 1.2, "口头汇报用骨架：数字与结论以论文为准", size=14, color=MUTED)

    # 2 problem
    slide = _new_slide(prs, "RSI 的风险不是“改不动”，是“改坏了看不出来”", "研究问题")
    _bullets(slide, 1.4, 3.2, 14.5, 12, [
        "Agent 的 harness（提示、控制流、可执行规则）可以被模型自己改写：STOP / DGM / Hyperagents / FlashRSI。",
        "候选只在有限开发题上按平均分选择：修好 5 题、改坏 4 题，净收益仍然为正。",
        "换用平均熵：模型可以通过压缩输出、退化模板制造“低熵但答错”的自信捷径。",
        "我们要回答：采用前能否发现“平均分看不出来”的逐题退步，并把它归因到一条可执行规则？",
    ], size=18)
    _rect(slide, 18.2, 4.4, 13.4, 8.4, LIGHT, MUTED,
          "平均分：把方向相反的退步抵消\n\n平均熵：可能奖励自信的错误\n\n需要的：尾部信号 + 可执行证据",
          size=16, shape=MSO_SHAPE.RECTANGLE)

    # 3 approach
    slide = _new_slide(prs, "两层验证：信号层筛选，证据层定罪", "方法总览")
    _rect(slide, 1.6, 4.0, 9.6, 3.2, RGBColor(0xEE, 0xF3, 0xF8), BLUE,
          "信号层\nΔH + 尾部聚合 + 双信号门控", size=16)
    _rect(slide, 12.4, 4.0, 9.6, 3.2, RGBColor(0xF7, 0xF1, 0xE8), ORANGE,
          "证据层\n冻结草稿 + 规则级反事实重放", size=16)
    _rect(slide, 23.2, 4.0, 8.6, 3.2, RGBColor(0xEE, 0xF5, 0xEF), GREEN,
          "决策\n正收益 + 零退步 + 无归因", size=16)
    _arrow(slide, 11.2, 5.6, 12.4, 5.6)
    _arrow(slide, 22.0, 5.6, 23.2, 5.6)
    _textbox(slide, 1.6, 8.4, 30, 1.2, "图：report/figures/flow_main.tex（TikZ 矢量）与 report/defense/flow_main.pptx（可编辑）",
             size=13, color=MUTED)
    _bullets(slide, 1.6, 10.4, 30, 6.4, [
        "Task Agent：Qwen2.5-7B，输出答案 + 答案片段末层 token 熵。",
        "Meta Agent：DeepSeek-V4-Flash，提出 Task / 自身策略修改。",
        "门控与重放均 0 API / 0 GPU，可在本机重复执行。",
    ], size=17)

    # 4 signal
    slide = _new_slide(prs, "逐题配对 ΔH 与三种尾部聚合", "信号层")
    _bullets(slide, 1.4, 3.2, 15.5, 12, [
        "ΔH_i = H_i(候选) − H_i(父版本)；ΔEM_i 只用于离线评价，不参与选择。",
        "B1 平均分：传统基线。",
        "B2 平均熵：越低越好，但会被自信错误骗过。",
        "B3a CVaR(ΔH)：只看熵变最大的 k 题。",
        "B3b 最差域：先按领域平均，再取最差。",
        "B3c Mean + λ·Std：均值与题间波动一起罚。",
    ], size=16)
    _rect(slide, 18.2, 4.2, 13.4, 9.2, LIGHT, MUTED,
          "CVaR_α(ΔH)\n= 最大 ⌈αn⌉ 个 ΔH 的均值\n\nWorstDomain\n= max_d mean(ΔH | domain=d)\n\nMeanStd\n= mean(ΔH) + λ·std(ΔH)",
          size=14, shape=MSO_SHAPE.RECTANGLE)

    # 5 gate
    slide = _new_slide(prs, "双信号门控：低父熵上的熵暴涨 + 低熵答案变脸", "信号层")
    _bullets(slide, 1.4, 3.2, 15.5, 12, [
        "权重 w_i = 1 / (max(0, H_i(父)) + ε)：父版本越自信，同一变化权重越大。",
        "信号一：答案变了且熵暴涨（原本确定，改完不确定）。",
        "信号二：答案变了但熵不升反降（仍然自信，但答案换了）。",
        "按风险分数取 Top-k，与同预算随机抽查比较。",
        "标签只用于离线评价召回率与精确率。",
    ], size=16)
    _rect(slide, 18.2, 4.2, 13.4, 9.2, RGBColor(0xEE, 0xF5, 0xEF), GREEN,
          "R_i = w_i (1.5 + 2ΔH)\n  if changed & ΔH > τ\n\nR_i = w_i (1.2 + |ΔH|)\n  if changed & ΔH ≤ 0\n\nR_i = w_i ΔH\n  if unchanged & ΔH > τ",
          size=13, shape=MSO_SHAPE.RECTANGLE)

    # 6 replay
    slide = _new_slide(prs, "离线反事实重放：只有关掉能恢复，才算这条规则的错", "证据层")
    _bullets(slide, 1.4, 3.2, 30, 12, [
        "冻结父版本真实草稿（模型原始输出、问题、上下文），作为回放世界。",
        "对候选规则序列，先执行完整候选，再逐条关闭一条规则重放。",
        "归因条件：完整候选把题改错，且关闭某条规则后又改对。",
        "适用边界：只能归因后处理规则；提示修改只能报告配对差异；规则交互需要组合干预。",
        "结论打包成证据，交回 Meta 做至多一次定向修复；仍不过则不采用。",
    ], size=17)

    # 7 protocol
    slide = _new_slide(prs, "六条实验线 + 三个公开数据集", "实验协议")
    _bullets(slide, 1.4, 3.2, 15.5, 12, [
        "B0 不修改；B1 平均分；B2 平均熵；B3 尾部风险。",
        "M-fixed：风险聚合 + 双信号 + 重放 + 零退步门槛。",
        "M-self：在 M-fixed 上允许 Meta 自改并影子验证。",
        "每域 16/8/12/12/40；最终测试封存，选择记录先写。",
    ], size=16)
    _rect(slide, 18.2, 4.2, 13.4, 9.2, LIGHT, MUTED,
          "HotpotQA（distractor）\n\n2WikiMultiHopQA（default）\n\nGSM8K（数学）\n\n指标：EM/F1、最差域、改善/退步、token 成本",
          size=15, shape=MSO_SHAPE.RECTANGLE)

    # 8 main results placeholder
    slide = _new_slide(prs, "主结果：表结构已固定，数字待正式运行", "实验")
    _bullets(slide, 1.4, 3.2, 30, 4, [
        "论文表 4 已固定字段：三域 EM/F1、最差域、逐题改善/退步、配对 Bootstrap 区间、成本。",
    ], size=16)
    table = slide.shapes.add_table(7, 5, Cm(2.0), Cm(6.2), Cm(29.5), Cm(8.0)).table
    headers = ["组别", "HotpotQA", "2Wiki", "GSM8K", "最差域 / 成本"]
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = header
        cell.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
        cell.text_frame.paragraphs[0].runs[0].font.name = FONT
    for i, arm in enumerate(["B0", "B1", "B2", "B3", "M-fixed", "M-self"], start=1):
        table.cell(i, 0).text = arm
        for j in range(1, 5):
            table.cell(i, j).text = "待填"
    _textbox(slide, 2.0, 15.2, 29.5, 1.2, "不要把“待填”念成结果；正式数字由 A 组脚本生成后替换。",
             size=14, color=RED)

    # 9-10 cases
    slide = _new_slide(prs, "失败案例：能定位，不等于能修对", "误差分析")
    _bullets(slide, 1.4, 3.2, 30, 12, [
        "案例 1（真实上游）：双人主演被 first_name 截成一人；关闭规则 EM 0→1，但补丁只做动词白名单，复数问法仍失败。",
        "案例 2（Meta 对照）：修好共同导演，却把“同句导演+演员”误判为共同导演；固定 20/32、自改 16/32，各新增 2 条退步。",
        "案例 3（Meta 自改）：代码确实执行，但首补丁与父版本相同；18/27、9/14，旧真实 8/16 不变。",
        "案例 4（受控）：6 个有害单元全部定位并修复，6 个正常未误修；换问法后 6/6 失效。",
    ], size=17)

    # 11 conclusion
    slide = _new_slide(prs, "结论：区分“平均变好”与“没有改坏”", "结论")
    _bullets(slide, 1.4, 3.2, 30, 12, [
        "平均分掩盖尾部退步；平均熵会被自信错误利用。",
        "配对 ΔH + 尾部聚合把退步显式化；烟雾日志上门控召回 1.00/0.83/1.00，随机 0.19/0.20/0.21。",
        "规则级反事实重放能定罪，但只覆盖可开关规则；修复的语义泛化仍是缺口。",
        "Meta 自改需要影子验证：代码变了 ≠ 策略变强。",
        "局限：三域主表未完成；token 熵不是语义熵；自然错误正例稀缺。",
    ], size=16)

    # 12 contributions
    slide = _new_slide(prs, "分工与 AI 使用（按 Git 记录核对）", "附录")
    _bullets(slide, 1.4, 3.2, 30, 12, [
        "A：数据与聚合、机制套件、离线消融、主表与三张图。",
        "B：LaTeX 工程、文献核实、引言/相关工作、误差分析、复现审计。",
        "C：主实验、Meta 对照、服务器同步与证据审计。",
        "AI 使用：Meta 改错文件被拒、旧输出误诊被拦、自改策略未晋级；详见 AI_USAGE.md。",
    ], size=17)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


def build_flow(out: Path):
    prs = Presentation()
    prs.slide_width = Cm(33.87)
    prs.slide_height = Cm(19.05)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def node(x, y, w, h, text, fill=LIGHT, line=MUTED, size=11, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        return _rect(slide, x, y, w, h, fill, line, text, size=size, shape=shape)

    task = node(3.0, 3.6, 6.4, 1.8, "任务智能体 A\n按 P 解题，输出答案与熵 H", RGBColor(0xEE, 0xF3, 0xF8), BLUE)
    cand = node(12.6, 3.6, 6.4, 1.8, "候选策略 P′\n提示 / 可执行规则", RGBColor(0xEE, 0xF3, 0xF8), BLUE)
    meta = node(12.6, 1.0, 6.4, 1.8, "元智能体 M\n读反馈，提出 P′", RGBColor(0xEE, 0xF3, 0xF8), BLUE)
    log = node(4.4, 6.4, 13.0, 1.8, "配对日志（逐题）\nEM、H、ΔH；答案是否变化 c", RGBColor(0xEE, 0xF3, 0xF8), BLUE)
    agg = node(2.2, 9.2, 6.6, 2.8, "风险敏感聚合\nB1 平均分 / B2 平均熵\nB3 CVaR、最差域、Mean+λStd", RGBColor(0xF7, 0xF1, 0xE8), ORANGE)
    gate = node(12.0, 9.2, 6.6, 2.8, "无标签双信号门控\n低父熵 + 熵暴涨\n低熵 + 答案变脸\n同预算 Top-k", RGBColor(0xEE, 0xF5, 0xEF), GREEN)
    replay = node(12.0, 12.6, 6.6, 2.2, "离线反事实重放\n冻结父草稿，逐条关闭规则\n仅当恢复正确才归因", RGBColor(0xF7, 0xF1, 0xE8), ORANGE)
    decision = node(7.8, 12.4, 3.2, 2.4, "正收益\n零退步\n无归因？", RGBColor(0xFF, 0xFA, 0xE8), MUTED, shape=MSO_SHAPE.DIAMOND)
    adopt = node(1.6, 16.2, 4.6, 1.5, "采用 P′", RGBColor(0xEE, 0xF5, 0xEF), GREEN)
    reject = node(7.6, 16.2, 4.8, 1.5, "拒绝，保留 P", RGBColor(0xF9, 0xEE, 0xEE), RED)
    repair = node(21.2, 12.6, 6.2, 2.2, "至多一次修复\n证据回传 M", RGBColor(0xF7, 0xF1, 0xE8), ORANGE)

    # arrows
    _arrow(slide, 15.8, 2.8, 15.8, 3.6)
    _arrow(slide, 12.6, 4.5, 9.4, 4.5)
    _arrow(slide, 6.2, 5.4, 6.2, 6.4)
    _arrow(slide, 15.8, 5.4, 15.8, 6.4)
    _arrow(slide, 6.2, 8.2, 5.5, 9.2)
    _arrow(slide, 15.8, 8.2, 15.3, 9.2)
    _arrow(slide, 15.3, 12.0, 15.3, 12.6)
    _arrow(slide, 12.0, 13.7, 11.0, 13.6)
    _arrow(slide, 5.5, 12.0, 7.8, 13.4)
    _arrow(slide, 8.6, 14.8, 3.9, 16.2)
    _arrow(slide, 10.2, 14.8, 10.0, 16.2)
    _arrow(slide, 18.6, 13.7, 21.2, 13.7)
    _arrow(slide, 24.3, 12.6, 24.3, 1.9)
    _arrow(slide, 24.3, 1.9, 19.0, 1.9)
    _textbox(slide, 1.2, 0.5, 31, 0.8, "可编辑主流程图初版：请人工在 PPT 中调整后导出 PDF", size=12, color=MUTED)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(build_defense(here / "defense_skeleton.pptx"))
    print(build_flow(here / "flow_main.pptx"))
