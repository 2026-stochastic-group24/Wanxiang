# -*- coding: utf-8 -*-
"""把 演讲稿.md 各节嵌入 汇报v2.pptx 的演讲者备注。"""
import re
from pathlib import Path
from pptx import Presentation

HERE = Path(__file__).resolve().parent
md = (HERE / '演讲稿.md').read_text(encoding='utf-8')

# 解析 "## S1 封面（15s）" 分节
sections = re.split(r'\n## ', md)
notes = {}
for sec in sections:
    m = re.match(r'S(\d+)[^\n]*\n(.+?)(?=\n---|\Z)', sec, re.S)
    if m:
        notes[int(m.group(1))] = m.group(2).strip()

prs = Presentation(HERE / '汇报v2.pptx')
assert len(prs.slides) == 10, f'expect 10 slides, got {len(prs.slides)}'
for i, slide in enumerate(prs.slides, 1):
    if i in notes:
        slide.notes_slide.notes_text_frame.text = notes[i]
prs.save(HERE / '汇报v2.pptx')
print('notes embedded for slides:', sorted(notes))
