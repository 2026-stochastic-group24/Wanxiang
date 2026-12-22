# -*- coding: utf-8 -*-
"""PPT 内容 QA：形状边界、重叠检测、文本溢出粗估。"""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
prs = Presentation(HERE / (sys.argv[1] if len(sys.argv) > 1 else '汇报v2.pptx'))
SW, SH = prs.slide_width, prs.slide_height

def inch(v):
    return round(Emu(v).inches, 2)

def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

for i, s in enumerate(prs.slides, 1):
    boxes = []
    print(f'--- slide {i} ---')
    for sh in s.shapes:
        box = (sh.left, sh.top, sh.left + sh.width, sh.top + sh.height)
        kind = sh.shape_type
        label = ''
        est_lines = 0
        if sh.has_text_frame:
            txt = sh.text_frame.text
            label = txt[:28].replace('\n', '|')
            # 粗估行数：按字号与宽度
            w_in = Emu(sh.width).inches
            for p in sh.text_frame.paragraphs:
                sz = 16
                for r in p.runs:
                    if r.font.size:
                        sz = r.font.size.pt
                        break
                chars = sum(len(r.text) for r in p.runs)
                if chars:
                    cpl = max(int(w_in * 96 / (sz * 1.05)), 8)   # 中文≈字号pt宽
                    est_lines += max(1, -(-chars // cpl))
            need_h = est_lines * (sz * 1.35) / 72.0
            h_in = Emu(sh.height).inches
            flag = '  !!OVERFLOW?' if need_h > h_in * 1.15 else ''
            print(f'  [{inch(sh.left)},{inch(sh.top)} {inch(sh.width)}x{inch(h_in)}] lines~{est_lines} need~{need_h:.1f}in{flag} {label}')
        else:
            print(f'  [{inch(sh.left)},{inch(sh.top)} {inch(sh.width)}x{inch(sh.height)}] <{kind}> {label}')
        boxes.append(box)
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            if overlap(boxes[a], boxes[b]):
                print(f'  !! overlap shape{a} x shape{b}')
    for sh in s.shapes:
        if sh.left < 0 or sh.top < 0 or sh.left + sh.width > SW or sh.top + sh.height > SH:
            print(f'  !! out-of-canvas: {sh.shape_type}')

