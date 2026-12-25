"""零复制 X 光学习追踪器：直接驱动真实的 MinerU 加载 -> 父子切分流水线并打印逐步日志。

用法示例（在 stage2_code 目录下执行）:
  # 1) 跑内置 21 页 MinerU 4.4.6 样本（日志直打控制台）
  uv run python -m solar_cz_ai.scripts.trace_mineru_pipeline

  # 2) 传入你自己 MinerU WebUI 产出的 JSON，完整日志落盘 + 结果存 JSON
  uv run python -m solar_cz_ai.scripts.trace_mineru_pipeline `
      --json-path "D:\\path\\to\\your_mineru_output.json" `
      --clearance-level L2_QUALITY_EQUIP `
      --workshop-scope WS-01 `
      --log-file ".\\trace_output.log" `
      --dump-result-json ".\\chunk_result.json" `
      --quiet-console
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from solar_cz_ai.rag._trace import get_preview_limit, set_preview_limit
from solar_cz_ai.rag.chunker import ParentChildChunker
from solar_cz_ai.rag.mineru_loader import LoadedDocument, load_mineru_json
from solar_cz_ai.schemas.rag_chunk import (
    ChunkingResult,
    ClearanceLevel,
    DocAccessMeta,
    WorkshopScope,
)

# script 位于 src/solar_cz_ai/scripts/trace_mineru_pipeline.py，向上 4 级即 stage2_code 根目录
_DEFAULT_FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sms_api_mineru_4_4_6.json"
)


def run_trace(
    json_path: Path,
    *,
    doc_id: str | None = None,
    source_file: str | None = None,
    department: str = "process_dept",
    clearance_level: ClearanceLevel = "L1_PUBLIC",
    workshop_scope: WorkshopScope = "ALL",
    parent_max_tokens: int = 1200,
    child_max_tokens: int = 300,
    child_overlap_tokens: int = 50,
    watermark_pattern: str | None = None,
    min_chars_per_page: float = 50.0,
    preview_chars: int = 120,
    log_file: Path | None = None,
    quiet_console: bool = False,
    dump_result_json: Path | None = None,
) -> tuple[LoadedDocument, ChunkingResult]:
    """挂载 DEBUG 日志并执行真实的 load_mineru_json -> ParentChildChunker 流水线。"""
    # ---- Step 0：校验输入文件并构造文档级权限元数据契约 DocAccessMeta ----
    resolved_path = json_path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"找不到输入 JSON 文件: {resolved_path}")

    # 剥离 MinerU 常见输出后缀，得到更干净的默认 doc_id / source_file
    stem = resolved_path.stem.replace("_middle", "").replace("_content_list", "")
    meta = DocAccessMeta(
        doc_id=doc_id or stem,
        source_file=source_file or f"{stem}.pdf",
        department=department,
        clearance_level=clearance_level,
        workshop_scope=workshop_scope,
    )

    # 挂在父 logger "solar_cz_ai.rag" 上：自动捕获 mineru_loader 与 chunker 两个子模块的日志，
    # 无需复制业务代码，也不会干扰业务代码的正常导入与调用。
    rag_logger = logging.getLogger("solar_cz_ai.rag")
    # 备份原现场配置，确保 finally 中无副作用还原（避免单测之间互相污染）
    prev_level = rag_logger.level
    prev_propagate = rag_logger.propagate
    prev_preview = get_preview_limit()
    added_handlers: list[logging.Handler] = []
    # 追踪日志本身已带清晰缩进与阶段标签，直接输出纯消息体避免时间戳刷屏干扰阅读
    formatter = logging.Formatter("%(message)s")

    try:
        set_preview_limit(preview_chars)
        rag_logger.setLevel(logging.DEBUG)
        # 关闭向上传播，防止消息同时被根 logger 再打印一遍造成日志重复
        rag_logger.propagate = False

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            # 强制 UTF-8 编码 + 覆盖模式("w")，保证每次重跑得到干净且中文不乱码的日志
            fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            rag_logger.addHandler(fh)
            added_handlers.append(fh)

        # 未开启 quiet_console（或未指定落盘文件）时，同步输出到控制台方便实时观察
        if not (quiet_console and log_file is not None):
            sh = logging.StreamHandler(sys.stdout)
            sh.setLevel(logging.DEBUG)
            sh.setFormatter(formatter)
            rag_logger.addHandler(sh)
            added_handlers.append(sh)

        size_kb = resolved_path.stat().st_size / 1024
        print("=" * 88)
        print(
            f"[Step 0] 输入文件检查 | path={resolved_path} | 大小={size_kb:.1f} KB | "
            f"doc_id={meta.doc_id!r} | clearance={meta.clearance_level}"
            f"(rank={meta.clearance_rank}) | workshop={meta.workshop_scope}"
        )
        print("=" * 88)

        # ---- Phase 1：真实调用 MinerU 加载器，原始 JSON -> LoadedDocument(CleanBlock[]) ----
        loaded_doc = load_mineru_json(
            resolved_path,
            watermark_pattern=watermark_pattern,
            min_chars_per_page=min_chars_per_page,
        )
        # ---- Phase 2：真实调用两级父子切分器，LoadedDocument -> ChunkingResult ----
        chunker = ParentChildChunker(
            parent_max_tokens=parent_max_tokens,
            child_max_tokens=child_max_tokens,
            child_overlap_tokens=child_overlap_tokens,
        )
        result = chunker.chunk_loaded_doc(loaded_doc, meta)

        # 可选：把最终 Pydantic 模型序列化为格式化 JSON，便于核对每个切块的完整字段
        if dump_result_json is not None:
            dump_result_json.parent.mkdir(parents=True, exist_ok=True)
            dump_result_json.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        # ---- 末尾漏斗汇总：一眼看清 JSON -> CleanBlock -> Parent/Child 的体量变化 ----
        cross_page_children = sum(1 for c in result.children if c.page_end is not None)
        print("=" * 88)
        print("[漏斗汇总] 端到端数据流:")
        print(
            f"  1) MinerU JSON ({size_kb:.1f} KB) -> LoadedDocument: "
            f"{loaded_doc.total_pages} 页 | {len(loaded_doc.blocks)} 个 CleanBlock | "
            f"单页均值={loaded_doc.avg_chars_per_page} 字"
        )
        if loaded_doc.quality_warning:
            print(f"     ⚠️ 质量告警: {loaded_doc.quality_warning}")
        print(
            f"  2) CleanBlock ({len(loaded_doc.blocks)}) -> ChunkingResult: "
            f"{len(result.parents)} 个 ParentChunk | {len(result.children)} 个 ChildChunk "
            f"(含 {cross_page_children} 个跨页子块)"
        )
        if log_file is not None:
            print(f"  3) 完整追踪日志已写入: {log_file.resolve()}")
        if dump_result_json is not None:
            print(f"  4) 最终切分结果 JSON 已写入: {dump_result_json.resolve()}")
        print("=" * 88)

        return loaded_doc, result
    finally:
        # 无论中途是否抛异常，都必须还原全局预览上限、logger 状态并显式 close 文件句柄
        # （否则 Windows 下日志文件会被进程锁住无法删除，单测也会出现 handler 累加泄漏）
        set_preview_limit(prev_preview)
        for handler in added_handlers:
            rag_logger.removeHandler(handler)
            handler.close()
        rag_logger.setLevel(prev_level)
        rag_logger.propagate = prev_propagate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="逐步追踪 MinerU JSON -> CleanBlock -> Parent/Child 切分全流程日志"
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=_DEFAULT_FIXTURE,
        help="MinerU 输出 JSON 路径（默认使用内置 21 页 sms_api_mineru_4_4_6.json）",
    )
    parser.add_argument("--doc-id", type=str, default=None, help="文档业务 ID（默认取文件名）")
    parser.add_argument(
        "--source-file", type=str, default=None, help="来源 PDF 文件名（默认 <stem>.pdf）"
    )
    parser.add_argument("--department", type=str, default="process_dept", help="归属部门")
    parser.add_argument(
        "--clearance-level",
        choices=["L1_PUBLIC", "L2_QUALITY_EQUIP", "L3_PROCESS_SECRET", "L4_COST_FINANCE"],
        default="L1_PUBLIC",
        help="文档密级",
    )
    parser.add_argument(
        "--workshop-scope",
        choices=["WS-01", "WS-02", "ALL"],
        default="ALL",
        help="适用车间范围",
    )
    parser.add_argument("--parent-max-tokens", type=int, default=1200, help="父块 Token 上限")
    parser.add_argument("--child-max-tokens", type=int, default=300, help="子块 Token 上限")
    parser.add_argument(
        "--child-overlap-tokens", type=int, default=50, help="子块滑动窗口重叠 Token 数"
    )
    parser.add_argument("--watermark-pattern", type=str, default=None, help="水印清洗正则")
    parser.add_argument(
        "--min-chars-per-page", type=float, default=50.0, help="低文本扫描件告警阈值"
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=120,
        help="日志单段文本预览上限字符数（设 0 表示不截断完整打印）",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="保存完整 UTF-8 追踪日志")
    parser.add_argument(
        "--quiet-console",
        action="store_true",
        help="配合 --log-file 使用，控制台仅打印起止与漏斗汇总",
    )
    parser.add_argument(
        "--dump-result-json",
        type=Path,
        default=None,
        help="保存最终 ChunkingResult JSON 供查看",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # 兼容 Windows PowerShell 默认 GBK 控制台避免中文乱码；
    # 加 hasattr 守卫是为了防止在 pytest 捕获 stdout 时（替换对象无 reconfigure 方法）报错。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _build_parser().parse_args(argv)
    run_trace(
        args.json_path,
        doc_id=args.doc_id,
        source_file=args.source_file,
        department=args.department,
        clearance_level=args.clearance_level,
        workshop_scope=args.workshop_scope,
        parent_max_tokens=args.parent_max_tokens,
        child_max_tokens=args.child_max_tokens,
        child_overlap_tokens=args.child_overlap_tokens,
        watermark_pattern=args.watermark_pattern,
        min_chars_per_page=args.min_chars_per_page,
        preview_chars=args.preview_chars,
        log_file=args.log_file,
        quiet_console=args.quiet_console,
        dump_result_json=args.dump_result_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
