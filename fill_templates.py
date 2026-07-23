#!/usr/bin/env python3
"""Fill STA templates from template_content.json."""

import json
import os
import shutil
import copy
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

with open('template_content.json', 'r', encoding='utf-8') as f:
    C = json.load(f)


def fill_paragraph(para, text):
    """Replace paragraph text while keeping formatting."""
    for run in para.runs:
        run.text = ""
    if para.runs:
        para.runs[0].text = text
    else:
        run = para.add_run(text)
        run.font.name = 'Times New Roman'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


def fill_template(input_file, output_file):
    """Fill a STA template."""
    shutil.copy2(input_file, output_file)
    doc = Document(output_file)
    paras = doc.paragraphs

    # Build lookup: paragraph text -> index
    def find(text_hint):
        for i, p in enumerate(paras):
            if text_hint in p.text:
                return i
        return None

    def fill_if_found(hint, text):
        i = find(hint)
        if i is not None:
            fill_paragraph(paras[i], text)

    # Theme and name
    fill_if_found('指南主题：', f'（一）指南主题：{C["project_theme"]}')
    fill_if_found('1.指南名称', f'1.指南名称：{C["project_name"]}')

    # (1) Background
    fill_if_found('简要说明本项目拟探索', C['bg'])

    # (2) Objectives
    fill_if_found('示例：针对', C['obj'])

    # (3) Research content - section titles
    fill_if_found('①XXXXXXXXXXXX研究', '①面向星敏观测数据的时空图节点表征与动态特征增强方法研究')
    fill_if_found('②XXXXXXXXXXXX研究', '②融合轨道约束与时空依赖的ST-GNN目标身份匹配模型研究')
    fill_if_found('③……', '③基于图序列预测的目标动态演化追踪与匹配置信度评估方法研究')

    # (3) Content paragraphs - fill 200-word placeholders in order
    content_texts = [C['c1'], C['c2'], C['c3']]
    ct_idx = 0
    for i, p in enumerate(paras):
        if '200' in p.text and '字左右表述' in p.text:
            if ct_idx < len(content_texts):
                fill_paragraph(p, content_texts[ct_idx])
                ct_idx += 1

    # (4) Indicators
    fill_if_found('①目标定位误差', C['ind1'])
    fill_if_found('②……', C['ind2'])
    fill_if_found('③……。', C['ind3'])

    # (5) Deliverables
    fill_if_found('①《……》工作总结报告', C['del1'])
    fill_if_found('②……模型/系统', C['del2'])
    fill_if_found('③发表或录用SCI/EI/核心期刊学术论文×篇', C['del3'])
    fill_if_found('④申请发明专利×项', C['del4'])

    # (6) Period
    fill_if_found('XX个月。', C['period'])

    # (7) Budget
    fill_if_found('XX万元。', C['budget'])

    # (8) Benefits
    fill_if_found('（可以从以下方面简要说明预期效益', C['benefit'])

    doc.save(output_file)
    print(f'Saved: {output_file}')


if __name__ == '__main__':
    files = os.listdir('.')
    t1, t2 = None, None
    for f in files:
        if 'STA' in f and '1' in f:
            t1 = f
        elif 'STA' in f and '2' in f:
            t2 = f

    if t1:
        fill_template(t1, '附件一（已填写）-基于图神经网络的海量空间目标数据关联方法研究.docx')
    if t2:
        fill_template(t2, '附件二（已填写）-指南信息表-基于图神经网络的海量空间目标数据关联方法研究.docx')

    print('Done!')
