#!/usr/bin/env python3
"""Create Appendix 1 and Appendix 2 DOCX files from JSON content."""

import json
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

def create_appendix(json_file, output_file, title_text):
    """Create a docx from appendix JSON content."""

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    doc = Document()

    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    # Set page margins
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(3.18)
        section.right_margin = Cm(3.18)

    # Title
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_para.add_run(title_text)
    title_run.bold = True
    title_run.font.size = Pt(16)
    title_run.font.name = 'Times New Roman'
    title_run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    # Add a blank line after title
    doc.add_paragraph()

    # Process sections
    for section in data['sections']:
        # Section heading
        heading_para = doc.add_paragraph()
        heading_run = heading_para.add_run(section['heading'])
        heading_run.bold = True
        heading_run.font.size = Pt(14)
        heading_run.font.name = 'Times New Roman'
        heading_run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

        # Section content paragraphs
        for content_text in section['content']:
            para = doc.add_paragraph()
            # First line indent
            para.paragraph_format.first_line_indent = Cm(0.74)
            para.paragraph_format.line_spacing = 1.5

            run = para.add_run(content_text)
            run.font.size = Pt(12)
            run.font.name = 'Times New Roman'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    doc.save(output_file)
    print(f'Created: {output_file}')

if __name__ == '__main__':
    create_appendix(
        'appendix1.json',
        '附件一：空间目标数据关联问题建模与时空图构建方法.docx',
        '附件一：空间目标数据关联问题建模与时空图构建方法'
    )
    create_appendix(
        'appendix2.json',
        '附件二：ST-GNN目标身份匹配模型架构与实验验证方案.docx',
        '附件二：ST-GNN目标身份匹配模型架构与实验验证方案'
    )
    print('Done!')
