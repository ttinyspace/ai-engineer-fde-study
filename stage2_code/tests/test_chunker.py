from __future__ import annotations

import uuid
from pathlib import Path

from solar_cz_ai.rag.chunker import ParentChildChunker
from solar_cz_ai.rag.mineru_loader import CleanBlock, LoadedDocument, load_mineru_json
from solar_cz_ai.schemas.rag_chunk import DocAccessMeta

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sms_api_mineru_4_4_6.json"


def test_markdown_fence_and_heading_stack() -> None:
    md = (
        "# 1 总则\n"
        "## 1.1 氩气吹扫\n"
        "```python\n"
        "# 这是代码注释，不能被误切为一级标题\n"
        "pressure_pa = 20.0\n"
        "```\n"
        "# 2 停炉规范\n"
        "拉晶异常时必须记录炉台号。\n"
    )
    meta = DocAccessMeta(doc_id="sop_01", source_file="sop.md")
    res = ParentChildChunker(parent_max_tokens=500, child_max_tokens=150).chunk_markdown(md, meta)

    assert len(res.parents) == 2
    assert res.parents[0].section_path == "1 总则 > 1.1 氩气吹扫"
    assert res.parents[1].section_path == "2 停炉规范"
    assert res.children[0].block_type == "code"
    assert "# 这是代码注释" in res.children[0].raw_text


def test_recursive_split_overlap_and_long_sentence_fallback() -> None:
    long_text = (
        "单晶炉引晶阶段需持续监控液面温度波动，防止位错产生影响成晶率。"
        "当副室真空度高于20Pa时必须立即暂停拉速提拉并执行氩气分段吹扫流程。"
        "连续出现三次断线时应通知工艺工程师核对主加热器功率曲线与热场位置。"
        + "A" * 400
    )
    meta = DocAccessMeta(doc_id="sop_02", source_file="sop.md")
    res = ParentChildChunker(
        parent_max_tokens=800, child_max_tokens=90, child_overlap_tokens=18
    ).chunk_markdown(f"## 2.1 断线处置\n{long_text}", meta)

    assert len(res.children) >= 3
    assert all(c.token_count <= 90 for c in res.children)
    assert any("AAAA" in c.raw_text for c in res.children)


def test_oversized_markdown_and_html_table_repeat_header() -> None:
    md_rows = "\n".join(
        f"| ALM-{i:03d} | 晶盛 | 加热器功率波动异常超限处置第{i}条 |" for i in range(1, 16)
    )
    md_table = f"| 报警码 | 厂商 | 处置动作 |\n| :--- | :--- | :--- |\n{md_rows}"
    html_rows = "".join(
        f"<tr><td>SC-{i:03d}</td><td>松瓷</td><td>炉压超限{i}</td></tr>" for i in range(1, 14)
    )
    html_table = (
        "表 3-2 报警对照\n"
        f"<table><tr><th>代码</th><th>厂商</th><th>说明</th></tr>{html_rows}</table>"
    )

    chunker = ParentChildChunker(
        parent_max_tokens=900, child_max_tokens=120, child_overlap_tokens=20
    )
    meta = DocAccessMeta(doc_id="alarm_tbl", source_file="alarm.pdf")
    res_md = chunker.chunk_markdown(f"## 3.1 晶盛报警\n{md_table}", meta)
    res_html = chunker.chunk_blocks(
        [CleanBlock(block_type="table", page_no=5, section_path="3.2 松瓷", content=html_table)],
        meta,
    )

    assert len(res_md.children) >= 2
    assert all("| 报警码 | 厂商 | 处置动作 |" in c.raw_text for c in res_md.children)
    assert len(res_html.children) >= 2
    assert all(
        "<tr><th>代码</th><th>厂商</th><th>说明</th></tr>" in c.raw_text
        for c in res_html.children
    )


def test_mineru_cross_page_preserves_page_no_bbox_and_rbac() -> None:
    doc = LoadedDocument(
        doc_name="recipe_secret",
        total_pages=7,
        avg_chars_per_page=300.0,
        blocks=[
            CleanBlock(
                block_type="text",
                page_no=3,
                section_path="2 工艺配方 > 2.1 复投拉速",
                content="第3页正文：复投阶段起始拉速控制在 1.15 mm/min，保持热场稳定。" * 3,
                bbox=[0.1, 0.2, 0.9, 0.4],
            ),
            CleanBlock(
                block_type="text",
                page_no=4,
                section_path="2 工艺配方 > 2.1 复投拉速",
                content="第4页正文：转入等径后需结合液口距传感器实时微调氩气流量。" * 3,
                bbox=[0.1, 0.1, 0.9, 0.3],
            ),
            CleanBlock(
                block_type="table",
                page_no=6,
                page_end=7,
                section_path="2 工艺配方 > 2.2 跨页参数表",
                content="| 参数 | 数值 |\n| --- | --- |\n| 功率 | 98.5kW |",
                bbox=[0.08, 0.25, 0.92, 0.85],
            ),
        ],
    )
    meta = DocAccessMeta(
        doc_id="recipe_1800",
        source_file="recipe_1800.pdf",
        clearance_level="L3_PROCESS_SECRET",
        workshop_scope="WS-01",
    )
    chunker = ParentChildChunker(
        parent_max_tokens=1200, child_max_tokens=100, child_overlap_tokens=15
    )
    res = chunker.chunk_loaded_doc(doc, meta)

    assert len(res.parents) == 2
    assert res.parents[0].page_span == (3, 4)
    assert res.parents[1].page_span == (6, 7)
    text_pages = {c.page_no for c in res.children if c.block_type == "text"}
    assert text_pages == {3, 4}
    assert all(c.clearance_rank == 3 and c.workshop_scope == "WS-01" for c in res.children)
    assert any(c.page_no == 4 and c.bbox == [0.1, 0.1, 0.9, 0.3] for c in res.children)
    tbl_children = [c for c in res.children if c.block_type == "table"]
    assert len(tbl_children) == 1
    assert tbl_children[0].page_no == 6
    assert tbl_children[0].page_end == 7


def test_deterministic_uuid5_idempotency() -> None:
    md = "## 1.1 规范\n当副室真空度高于 20Pa 时，立即暂停拉速。"
    meta = DocAccessMeta(doc_id="sop_idem", source_file="sop.md")
    chunker = ParentChildChunker()
    r1 = chunker.chunk_markdown(md, meta)
    r2 = chunker.chunk_markdown(md, meta)

    assert [p.parent_id for p in r1.parents] == [p.parent_id for p in r2.parents]
    assert [c.chunk_id for c in r1.children] == [c.chunk_id for c in r2.children]
    assert uuid.UUID(r1.children[0].chunk_id).version == 5


def test_end_to_end_mineru_4_4_6_fixture_to_chunks() -> None:
    doc = load_mineru_json(FIXTURE_PATH)
    meta = DocAccessMeta(
        doc_id="sms_api_v1",
        source_file="sms_api.pdf",
        clearance_level="L1_PUBLIC",
        workshop_scope="ALL",
    )
    res = ParentChildChunker(
        parent_max_tokens=1200,
        child_max_tokens=240,
        child_overlap_tokens=30,
    ).chunk_loaded_doc(doc, meta)

    assert len(res.parents) > 0
    assert len(res.children) > len(res.parents)

    sec_1_3_3 = "1 普通短信发送 > 1.3短信提交响应 > 1.3.3响应状态值说明"
    tbl_parents = [
        p for p in res.parents if p.block_type == "table" and p.section_path == sec_1_3_3
    ]
    assert len(tbl_parents) == 1
    assert tbl_parents[0].page_span == (6, 7)

    tbl_children = [
        c for c in res.children if c.block_type == "table" and c.section_path == sec_1_3_3
    ]
    assert len(tbl_children) >= 2
    assert all(c.page_no == 6 and c.page_end == 7 for c in tbl_children)
    assert all("| 代码 | 说明 |\n| --- | --- |" in c.raw_text for c in tbl_children)

    stitched_children = [
        c
        for c in res.children
        if c.block_type == "text"
        and c.section_path == "1 普通短信发送 > 1.3短信提交响应 > 1.3.1文本格式说明"
        and "或者提交时needstatus 不等于 true" in c.raw_text
    ]
    assert len(stitched_children) == 1
    assert stitched_children[0].page_no == 5
    assert stitched_children[0].page_end == 6
