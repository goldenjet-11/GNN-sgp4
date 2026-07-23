#!/usr/bin/env python3
"""
Apply Track Changes (revision mode) to a DOCX document.
Reads modification text from modifications.json to avoid encoding issues.
"""

import zipfile
import json
import shutil
from xml.etree import ElementTree as ET
from datetime import datetime

# Configuration
INPUT_FILE = "基于图神经网络的海量空间目标数据关联方法研究（公开）.docx"
OUTPUT_FILE = "基于图神经网络的海量空间目标数据关联方法研究（公开）-修订版.docx"
JSON_FILE = "modifications.json"

AUTHOR = "Reviewer"
DATE = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")

# Namespace
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

ET.register_namespace('w', W)
ET.register_namespace('r', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships')
ET.register_namespace('w14', 'http://schemas.microsoft.com/office/word/2010/wordml')
ET.register_namespace('mc', 'http://schemas.openxmlformats.org/markup-compatibility/2006')
ET.register_namespace('wpc', 'http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas')
ET.register_namespace('o', 'urn:schemas-microsoft-com:office:office')
ET.register_namespace('m', 'http://schemas.openxmlformats.org/officeDocument/2006/math')
ET.register_namespace('v', 'urn:schemas-microsoft-com:vml')
ET.register_namespace('wp14', 'http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing')
ET.register_namespace('wp', 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing')
ET.register_namespace('w10', 'urn:schemas-microsoft-com:office:word')
ET.register_namespace('w15', 'http://schemas.microsoft.com/office/word/2012/wordml')
ET.register_namespace('wpg', 'http://schemas.microsoft.com/office/word/2010/wordprocessingGroup')
ET.register_namespace('wpi', 'http://schemas.microsoft.com/office/word/2010/wordprocessingInk')
ET.register_namespace('wne', 'http://schemas.microsoft.com/office/word/2006/wordml')
ET.register_namespace('wps', 'http://schemas.microsoft.com/office/word/2010/wordprocessingShape')
ET.register_namespace('wpsCustomData', 'http://www.wps.cn/officeDocument/2013/wpsCustomData')

# Revision ID counter
_rev_id = [0]

def next_rid():
    _rev_id[0] += 1
    return _rev_id[0]


def W_(tag):
    return f"{{{W}}}{tag}"


def make_run(text, font="SimSun", bold=False, sz="24"):
    """Create a w:r with w:t."""
    r = ET.Element(W_("r"))
    rPr = ET.SubElement(r, W_("rPr"))
    ET.SubElement(rPr, W_("rFonts"), {
        W_("ascii"): "Times New Roman",
        W_("hAnsi"): "Times New Roman",
        W_("eastAsia"): font,
        W_("cs"): "Times New Roman",
    })
    if bold:
        ET.SubElement(rPr, W_("b"))
    ET.SubElement(rPr, W_("sz"), {W_("val"): sz})
    ET.SubElement(rPr, W_("szCs"), {W_("val"): sz})
    t = ET.SubElement(r, W_("t"))
    t.text = text
    return r


def make_del(runs, rid=None):
    """Wrap runs in w:del."""
    if rid is None:
        rid = next_rid()
    del_el = ET.Element(W_("del"), {
        W_("id"): str(rid),
        W_("author"): AUTHOR,
        W_("date"): DATE,
    })
    for r in runs:
        del_el.append(r)
    return del_el


def make_ins(runs, rid=None):
    """Wrap runs in w:ins."""
    if rid is None:
        rid = next_rid()
    ins_el = ET.Element(W_("ins"), {
        W_("id"): str(rid),
        W_("author"): AUTHOR,
        W_("date"): DATE,
    })
    for r in runs:
        ins_el.append(r)
    return ins_el


def extract_para_text(para_el):
    """Extract plain text from a paragraph element."""
    texts = []
    for t in para_el.iter(W_("t")):
        if t.text:
            texts.append(t.text)
    return "".join(texts)


def make_tracked_para(old_text, new_text, sz="24"):
    """Create a paragraph showing tracked changes: deleted old text + inserted new text."""
    para = ET.Element(W_("p"))

    pPr = ET.SubElement(para, W_("pPr"))
    rPr = ET.SubElement(pPr, W_("rPr"))
    ET.SubElement(rPr, W_("rFonts"), {
        W_("ascii"): "Times New Roman",
        W_("hAnsi"): "Times New Roman",
        W_("eastAsia"): "SimSun",
        W_("cs"): "Times New Roman",
    })
    ET.SubElement(rPr, W_("sz"), {W_("val"): sz})
    ET.SubElement(rPr, W_("szCs"), {W_("val"): sz})
    ET.SubElement(pPr, W_("ind"), {
        W_("firstLine"): "480",
        W_("firstLineChars"): "200",
    })
    ET.SubElement(pPr, W_("spacing"), {
        W_("line"): "360",
        W_("lineRule"): "auto",
    })

    if old_text:
        del_runs = [make_run(old_text, sz=sz)]
        para.append(make_del(del_runs))

    if new_text:
        ins_runs = [make_run(new_text, sz=sz)]
        para.append(make_ins(ins_runs))

    return para


def make_new_para(text, sz="24", first_line_indent=True):
    """Create a new inserted paragraph."""
    para = ET.Element(W_("p"))

    pPr = ET.SubElement(para, W_("pPr"))
    rPr = ET.SubElement(pPr, W_("rPr"))
    ET.SubElement(rPr, W_("rFonts"), {
        W_("ascii"): "Times New Roman",
        W_("hAnsi"): "Times New Roman",
        W_("eastAsia"): "SimSun",
        W_("cs"): "Times New Roman",
    })
    ET.SubElement(rPr, W_("sz"), {W_("val"): sz})
    ET.SubElement(rPr, W_("szCs"), {W_("val"): sz})
    ET.SubElement(pPr, W_("spacing"), {
        W_("line"): "360",
        W_("lineRule"): "auto",
    })
    if first_line_indent:
        ET.SubElement(pPr, W_("ind"), {
            W_("firstLine"): "480",
            W_("firstLineChars"): "200",
        })

    ins_runs = [make_run(text, sz=sz)]
    para.append(make_ins(ins_runs))
    return para


def make_new_heading(text, level="28"):
    """Create a new section heading (inserted)."""
    para = ET.Element(W_("p"))

    pPr = ET.SubElement(para, W_("pPr"))
    rPr = ET.SubElement(pPr, W_("rPr"))
    ET.SubElement(rPr, W_("rFonts"), {
        W_("ascii"): "Times New Roman",
        W_("hAnsi"): "Times New Roman",
        W_("eastAsia"): "SimHei",
        W_("cs"): "Times New Roman",
    })
    ET.SubElement(rPr, W_("b"))
    ET.SubElement(rPr, W_("sz"), {W_("val"): level})
    ET.SubElement(rPr, W_("szCs"), {W_("val"): level})

    ins_runs = [make_run(text, font="SimHei", bold=True, sz=level)]
    para.append(make_ins(ins_runs))
    return para


def make_deleted_para(text, sz="24"):
    """Create a paragraph showing full deletion."""
    para = ET.Element(W_("p"))
    pPr = ET.SubElement(para, W_("pPr"))
    rPr = ET.SubElement(pPr, W_("rPr"))
    ET.SubElement(rPr, W_("rFonts"), {
        W_("ascii"): "Times New Roman",
        W_("hAnsi"): "Times New Roman",
        W_("eastAsia"): "SimSun",
        W_("cs"): "Times New Roman",
    })
    ET.SubElement(rPr, W_("sz"), {W_("val"): sz})
    ET.SubElement(rPr, W_("szCs"), {W_("val"): sz})

    del_runs = [make_run(text, sz=sz)]
    para.append(make_del(del_runs))
    return para


# Track matching keys used to find paragraphs
MATCH_KEYS = [
    "面向日益拥挤的空间环境",               # purpose
    "针对一万颗卫星搭载星敏感器获取",         # content 1
    "针对三千颗目标卫星库中观测目标",         # content 2
    "针对空间目标机动、姿态调整",            # content 3
    "在3000颗卫星场景下，基于星敏观测的目标身份匹配准确率不低于80%",  # indicator 1
    "在3000颗卫星场景下，目标识别召回率不低于80%",  # indicator 2
    "发表或录用SCI/EI/核心期刊学术论文2篇",   # pub papers
    "研究内容",                              # section heading
    "成果形式",                              # deliverables heading
]


def modify_document():
    """Apply tracked changes to the document."""

    # Load modification texts from JSON
    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        mods = json.load(f)

    # Read the docx
    with zipfile.ZipFile(INPUT_FILE, 'r') as zin:
        doc_xml = zin.read('word/document.xml')

    root = ET.fromstring(doc_xml)
    body = root.find(W_("body"))

    # Get all paragraphs
    paragraphs = list(body.findall(W_("p")))
    print(f"Found {len(paragraphs)} paragraphs")

    # Extract text from each paragraph
    para_texts = []
    for i, p in enumerate(paragraphs):
        text = extract_para_text(p)
        para_texts.append((i, p, text))

    para_map = {i: p for i, p, t in para_texts}

    def find_para(partial_text):
        for i, p, t in para_texts:
            if partial_text in t:
                return i, p, t
        return None, None, None

    def get_body_pos(element):
        return list(body).index(element)

    # =====================================================================
    # 1. Add research background section before research content
    # =====================================================================
    content_idx, content_p, content_text = find_para(MATCH_KEYS[7])  # "研究内容"
    purpose_idx, purpose_p, purpose_text = find_para(MATCH_KEYS[0])

    if content_idx is not None:
        insert_pos = get_body_pos(para_map[content_idx])

        new_paras = [
            make_new_heading("国内外研究现状与分析"),
            make_new_para(mods['bg_text_1']),
            make_new_para(mods['bg_text_2']),
        ]

        for i, np in enumerate(new_paras):
            body.insert(insert_pos + i, np)
        print("  + Added research background section")

    # =====================================================================
    # 2. Modify research purpose
    # =====================================================================
    pur_idx, pur_p, pur_text = find_para(MATCH_KEYS[0])
    if pur_idx is not None:
        pos = get_body_pos(para_map[pur_idx])
        new_para = make_tracked_para(pur_text, mods['new_purpose'], sz="24")
        body.remove(para_map[pur_idx])
        body.insert(pos, new_para)
        para_map[pur_idx] = new_para
        print("  ~ Modified research purpose")

    # =====================================================================
    # 3. Modify research content 1
    # =====================================================================
    c1_idx, c1_p, c1_text = find_para(MATCH_KEYS[1])
    if c1_idx is not None:
        pos = get_body_pos(para_map[c1_idx])
        new_para = make_tracked_para(c1_text, mods['new_c1'], sz="24")
        body.remove(para_map[c1_idx])
        body.insert(pos, new_para)
        para_map[c1_idx] = new_para
        print("  ~ Modified research content 1")

    # =====================================================================
    # 4. Modify research content 2
    # =====================================================================
    c2_idx, c2_p, c2_text = find_para(MATCH_KEYS[2])
    if c2_idx is not None:
        pos = get_body_pos(para_map[c2_idx])
        new_para = make_tracked_para(c2_text, mods['new_c2'], sz="24")
        body.remove(para_map[c2_idx])
        body.insert(pos, new_para)
        para_map[c2_idx] = new_para
        print("  ~ Modified research content 2")

    # =====================================================================
    # 5. Modify research content 3
    # =====================================================================
    c3_idx, c3_p, c3_text = find_para(MATCH_KEYS[3])
    if c3_idx is not None:
        pos = get_body_pos(para_map[c3_idx])
        new_para = make_tracked_para(c3_text, mods['new_c3'], sz="24")
        body.remove(para_map[c3_idx])
        body.insert(pos, new_para)
        para_map[c3_idx] = new_para
        print("  ~ Modified research content 3")

    # =====================================================================
    # 6. Modify technical indicators
    # =====================================================================
    ti1_idx, ti1_p, ti1_text = find_para(MATCH_KEYS[4])
    if ti1_idx is not None:
        pos = get_body_pos(para_map[ti1_idx])
        new_para = make_tracked_para(ti1_text, mods['new_tech_indicator'], sz="24")
        body.remove(para_map[ti1_idx])
        body.insert(pos, new_para)
        para_map[ti1_idx] = new_para
        print("  ~ Modified technical indicator 1")

    # Delete separate recall indicator (merged into indicator 1)
    ti2_idx, ti2_p, ti2_text = find_para(MATCH_KEYS[5])
    if ti2_idx is not None:
        pos = get_body_pos(para_map[ti2_idx])
        del_para = make_deleted_para(ti2_text, sz="24")
        body.remove(para_map[ti2_idx])
        body.insert(pos, del_para)
        para_map[ti2_idx] = del_para
        print("  - Deleted duplicate technical indicator (merged)")

    # =====================================================================
    # 7. Add technical approach and research plan sections
    # =====================================================================
    form_idx, form_p, form_text = find_para(MATCH_KEYS[8])  # "成果形式"
    if form_idx is not None:
        pos = get_body_pos(para_map[form_idx])

        new_section_paras = [
            make_new_heading("技术路线与研究方法"),
            make_new_para(mods['tech_text']),
            make_new_heading("研究计划与进度安排"),
            make_new_para(mods['schedule_text']),
        ]

        for i, np in enumerate(new_section_paras):
            body.insert(pos + i, np)
        print("  + Added technical approach and research plan sections")

    # =====================================================================
    # 8. Modify publication deliverables
    # =====================================================================
    pub_idx, pub_p, pub_text = find_para(MATCH_KEYS[6])
    if pub_idx is not None:
        pos = get_body_pos(para_map[pub_idx])
        new_para = make_tracked_para(pub_text, mods['new_pub'], sz="24")
        body.remove(para_map[pub_idx])
        body.insert(pos, new_para)
        para_map[pub_idx] = new_para
        print("  ~ Modified publication deliverables")

    # =====================================================================
    # Save the modified document
    # =====================================================================
    modified_xml = ET.tostring(root, encoding='unicode')

    with zipfile.ZipFile(INPUT_FILE, 'r') as zin:
        all_files = zin.namelist()
        with zipfile.ZipFile(OUTPUT_FILE, 'w', zipfile.ZIP_DEFLATED) as zout:
            for item in all_files:
                if item == 'word/document.xml':
                    zout.writestr(item, modified_xml.encode('utf-8'))
                else:
                    zout.writestr(item, zin.read(item))

    print(f"\nDone! Output: {OUTPUT_FILE}")
    print(f"Total revision marks: {_rev_id[0]}")


if __name__ == '__main__':
    modify_document()
