"""Tests for mineru_loader against real MinerU 4.4.6 JSON and legacy 2.x fallback."""

import json
from pathlib import Path

from solar_cz_ai.rag.mineru_loader import load_mineru_json

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sms_api_mineru_4_4_6.json"


def test_load_real_mineru_4_4_6_21_pages() -> None:
    doc = load_mineru_json(FIXTURE_PATH)

    assert doc.total_pages == 21
    assert doc.quality_warning is None
    assert doc.avg_chars_per_page > 100

    # 1. 版面杂项（page_number / index）必须全部跳过
    assert all(b.block_type not in {"page_number", "index", "header", "footer"} for b in doc.blocks)

    # 2. 跨页章节路径 section_path 必须精准匹配真实层级（含无空格编号 & 未编号子标题不串层）
    sec_1_3_3_tables = [
        b
        for b in doc.blocks
        if b.block_type == "table"
        and b.section_path == "1 普通短信发送 > 1.3短信提交响应 > 1.3.3响应状态值说明"
    ]
    assert len(sec_1_3_3_tables) == 1
    t_1_3_3 = sec_1_3_3_tables[0]
    assert t_1_3_3.page_no == 6
    assert t_1_3_3.page_end == 7
    assert "| 0 | 提交成功 |" in t_1_3_3.content
    assert "| 120 | 内容不在白名单模板中 |" in t_1_3_3.content
    assert t_1_3_3.content.count("| --- | --- |") == 1

    # 2.2 参数定义跨页表（第8-9页）合并成单块
    sec_2_2_tables = [
        b
        for b in doc.blocks
        if b.block_type == "table" and b.section_path == "2 变量短信发送 > 2.2参数定义"
    ]
    assert len(sec_2_2_tables) == 1
    t_2_2 = sec_2_2_tables[0]
    assert t_2_2.page_no == 8
    assert t_2_2.page_end == 9
    assert "account" in t_2_2.content
    assert "resptype" in t_2_2.content

    # 8.2 参数定义跨页表（第18-19页）与标题空格兼容
    sec_8_2_tables = [
        b
        for b in doc.blocks
        if b.block_type == "table" and b.section_path == "8 查询状态报告 > 8.2 参数定义"
    ]
    assert len(sec_8_2_tables) == 1
    assert sec_8_2_tables[0].page_no == 18
    assert sec_8_2_tables[0].page_end == 19

    # 3. 跨页正文 continues_prev 缝合
    stitched_5_6 = [
        b
        for b in doc.blocks
        if b.block_type == "text" and "或者提交时needstatus 不等于 true" in b.content
    ]
    assert len(stitched_5_6) == 1
    assert stitched_5_6[0].page_no == 5
    assert stitched_5_6[0].page_end == 6

    stitched_9_10 = [
        b
        for b in doc.blocks
        if b.block_type == "text"
        and b.section_path == "2 变量短信发送 > 2.3提交响应 > 2.3.1文本格式说明"
        and "格式错误的条数为 1 条" in b.content
    ]
    assert len(stitched_9_10) == 1
    assert stitched_9_10[0].page_no == 9
    assert stitched_9_10[0].page_end == 10

    # 4. 表格 captions dict 列表提取 & image_source 路径映射
    sec_2_3_3_tables = [
        b
        for b in doc.blocks
        if b.block_type == "table"
        and b.section_path == "2 变量短信发送 > 2.3提交响应 > 2.3.3响应状态值说明"
    ]
    assert len(sec_2_3_3_tables) == 1
    t_2_3_3 = sec_2_3_3_tables[0]
    assert t_2_3_3.content.startswith("响应的值在 1.2.3 的基础上增加:")
    assert t_2_3_3.img_path is not None
    assert t_2_3_3.img_path.endswith("images/page_9_table_9.webp")

    # 5. code 块保留 & 未编号子标题 "提交失败" 不污染同级 2.3.2
    code_blocks = [b for b in doc.blocks if b.block_type == "code"]
    assert len(code_blocks) >= 4
    sec_2_3_2_codes = [
        b
        for b in code_blocks
        if b.section_path == "2 变量短信发送 > 2.3提交响应 > 2.3.2JSON 格式说明"
    ]
    assert len(sec_2_3_2_codes) == 1


def test_empty_page_quality_warning(tmp_path: Path) -> None:
    sample = {
        "pages": [
            {"page_idx": 0, "blocks": [{"type": "text", "content": "机密"}]},
            {"page_idx": 1, "blocks": []},
            {"page_idx": 2, "blocks": [{"type": "page_number", "content": "3"}]},
        ]
    }
    p = tmp_path / "scanned_empty.json"
    p.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")

    doc = load_mineru_json(p)
    assert doc.total_pages == 3
    assert doc.quality_warning is not None
    assert "疑似空扫/加密PDF" in doc.quality_warning


def test_legacy_mineru_2x_flat_list_compatibility(tmp_path: Path) -> None:
    legacy = [
        {"type": "header", "page_idx": 0, "text": "内部资料 第1页"},
        {"type": "text", "page_idx": 0, "text_level": 1, "text": "1 总则"},
        {
            "type": "table",
            "page_idx": 1,
            "table_caption": ["表 1-1 参数"],
            "table_body": "<table><tr><td>A</td><td>1</td></tr></table>",
            "img_path": "images/t1.jpg",
        },
        {
            "type": "image",
            "page_idx": 1,
            "img_caption": ["图 1-1 架构"],
            "img_path": "images/fig1.jpg",
        },
    ]
    p = tmp_path / "legacy_content_list.json"
    p.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

    doc = load_mineru_json(p)
    assert doc.doc_name == "legacy"
    assert doc.total_pages == 2
    assert len(doc.blocks) == 3
    assert doc.blocks[0].block_type == "title"
    assert doc.blocks[1].block_type == "table"
    assert doc.blocks[1].section_path == "1 总则"
    assert "表 1-1 参数" in doc.blocks[1].content
    assert "<table>" in doc.blocks[1].content
    assert doc.blocks[2].block_type == "image"
    assert doc.blocks[2].content == "图 1-1 架构"
    assert doc.blocks[2].img_path is not None and doc.blocks[2].img_path.endswith("images/fig1.jpg")
