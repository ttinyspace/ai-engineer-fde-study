from __future__ import annotations

import logging
from pathlib import Path

from solar_cz_ai.rag._trace import get_preview_limit
from solar_cz_ai.schemas.rag_chunk import ChunkingResult
from solar_cz_ai.scripts.trace_mineru_pipeline import main, run_trace

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sms_api_mineru_4_4_6.json"


def test_run_trace_writes_detailed_log_and_result_json(tmp_path: Path) -> None:
    log_path = tmp_path / "trace.log"
    result_path = tmp_path / "result.json"

    rag_logger = logging.getLogger("solar_cz_ai.rag")
    before_handlers = list(rag_logger.handlers)
    before_level = rag_logger.level
    before_propagate = rag_logger.propagate
    before_preview = get_preview_limit()

    loaded_doc, chunk_res = run_trace(
        FIXTURE_PATH,
        clearance_level="L2_QUALITY_EQUIP",
        workshop_scope="WS-01",
        parent_max_tokens=1200,
        # tiktoken(o200k_base) 对中文的 token 计数比离线正则估算更紧凑，
        # 设为 150 可在两种分词器下都稳定触发 [Overlap 出队] 日志分支。
        child_max_tokens=150,
        child_overlap_tokens=20,
        log_file=log_path,
        quiet_console=True,
        dump_result_json=result_path,
    )

    assert loaded_doc.total_pages == 21
    assert len(loaded_doc.blocks) > 0
    assert len(chunk_res.parents) > 0
    assert len(chunk_res.children) > len(chunk_res.parents)

    # 验证日志 handler、级别与预览配置在 finally 中被完整还原，无文件句柄泄漏
    assert rag_logger.handlers == before_handlers
    assert rag_logger.level == before_level
    assert rag_logger.propagate == before_propagate
    assert get_preview_limit() == before_preview

    # 验证导出的 ChunkingResult JSON 可被 Pydantic 强校验还原
    parsed = ChunkingResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert len(parsed.parents) == len(chunk_res.parents)
    assert len(parsed.children) == len(chunk_res.children)
    assert all(c.clearance_rank == 2 and c.workshop_scope == "WS-01" for c in parsed.children)

    # 验证追踪日志覆盖了 Phase 1 与 Phase 2 的全部核心方法
    log_text = log_path.read_text(encoding="utf-8")
    expected_markers = [
        "load_mineru_json",
        "SKIP_BLOCK_TYPES",
        "_infer_heading_level",
        "_merge_markdown_table",
        "_stitch_text",
        "_resolve_total_pages",
        "chunk_blocks",
        "_group_parents",
        "_split_parent_to_children",
        "split_table_with_header",
        "recursive_split_text",
        "Overlap",
        "make_deterministic_uuid",
        "embedding_text",
    ]
    for marker in expected_markers:
        assert marker in log_text, f"追踪日志缺少关键标记: {marker}"


def test_trace_cli_main_returns_zero(tmp_path: Path) -> None:
    log_path = tmp_path / "cli_trace.log"
    exit_code = main(
        [
            "--json-path",
            str(FIXTURE_PATH),
            "--log-file",
            str(log_path),
            "--quiet-console",
        ]
    )
    assert exit_code == 0
    assert log_path.is_file()
    assert log_path.stat().st_size > 1000
