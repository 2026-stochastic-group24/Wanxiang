# -*- coding: utf-8 -*-
"""汇报 PPT v2：主张式标题 + 设计系统 + 原生图形。输出 slides/汇报v2.pptx"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
Q3 = HERE.parent / 'q3_solution' / 'experiments'
Q1 = HERE.parent / 'q1_repro' / 'results'
Q2R = HERE.parent / 'q2_compare' / 'results'

NAVY = RGBColor(0x1F, 0x4E, 0x79)
ORANGE = RGBColor(0xED, 0x7D, 0x31)
TEAL = RGBColor(0x13, 0x84, 0x77)
GRAY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x20, 0x27, 0x31)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)
RED = RGBColor(0xC0, 0x50, 0x4D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
PAGE = [0]


def _no_line(shape):
    shape.line.fill.background()


def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None, shadow=False):
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line:
        sp.line.color.rgb = line; sp.line.width = Pt(1)
    else:
        _no_line(sp)
    sp.shadow.inherit = False
    return sp


def text(s, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True):
    """runs: [(txt, size, bold, color)] 每项一段；或 [[(txt,size,bold,color),...]] 同段多 run"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for item in runs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        parts = item if isinstance(item, list) else [item]
        for t, sz, b, c in parts:
            r = p.add_run(); r.text = t
            r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = c
    return tb


def base(kicker, title, accent=NAVY):
    """标准内容页骨架：左侧强调条 + kicker + 主张式标题 + 页脚。"""
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    rect(s, 0.5, 0.42, 0.14, 0.95, accent)
    text(s, 0.82, 0.40, 11.8, 0.32, [(kicker, 13, True, ORANGE)])
    text(s, 0.82, 0.70, 12.2, 0.75, [(title, 25, True, DARK)])
    text(s, 0.5, 7.08, 8, 0.3, [('2026随机过程24组 · 万象光伏次日功率预测', 10, False, GRAY)])
    text(s, 12.3, 7.08, 0.6, 0.3, [(f'{PAGE[0]:02d}', 10, True, GRAY)], align=PP_ALIGN.RIGHT)
    return s


def stat_card(s, x, y, w, h, num, cap, num_color=NAVY, bg=LIGHT, num_size=30):
    rect(s, x, y, w, h, bg, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.15, y + 0.12, w - 0.3, h * 0.55, [(num, num_size, True, num_color)],
         align=PP_ALIGN.CENTER)
    text(s, x + 0.12, y + h - 0.62, w - 0.24, 0.55, [(cap, 11, False, GRAY)],
         align=PP_ALIGN.CENTER)


def chip(s, x, y, w, h, txt, fg=DARK, bg=LIGHT, size=12, bold=False, line=None):
    rect(s, x, y, w, h, bg, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=line)
    lines = txt.split('\n')
    text(s, x + 0.1, y, w - 0.2, h, [(ln, size, bold, fg) for ln in lines],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def pic(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw['width'] = Inches(w)
    if h: kw['height'] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def style_table(tbl, header_fill=NAVY, size=12, best_col=None, best_rows=()):
    for i, row in enumerate(tbl.rows):
        for j, cell in enumerate(row.cells):
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if i == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xEA, 0xF0, 0xF7)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.color.rgb = WHITE if i == 0 else DARK
                    if i == 0:
                        r.font.bold = True
                    if best_col is not None and j == best_col and i in best_rows:
                        r.font.bold = True; r.font.color.rgb = ORANGE
