"""Phase 1｜MinerU JSON 清洗与标准化加载器。

数据流位置：
  MinerU 输出的原始 JSON（4.x pages->blocks 或旧版 2.x 扁平 content_list）
    -> 过滤页眉/页脚/页码/目录等版面噪声
    -> 维护标题层级栈，生成面包屑章节路径 section_path
    -> 缝合跨页正文与跨页 Markdown 表格（continues_prev=True）
    -> 产出标准化的 LoadedDocument（内含 CleanBlock 列表），供下游消费：
       - Day 15 ParentChildChunker 切分
       - Day 16 Qdrant 向量入库与原 PDF 高亮溯源
       - Day 23 VLM 视觉大模型对 image 块读图回填
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from solar_cz_ai.rag._trace import preview, short_bbox

logger = logging.getLogger(__name__)

# 版面噪声块类型：对 RAG 检索毫无语义价值（甚至污染相似度），直接丢弃
SKIP_BLOCK_TYPES = {"header", "footer", "page_number", "aside_text", "index"}
# 标题块类型：用于更新标题层级栈 heading_stack，生成准确的章节面包屑
TITLE_BLOCK_TYPES = {"title", "doc_title", "paragraph_title"}

# 匹配章节开头的数字编号（如 "1 普通短信发送"、"1.3.3响应状态值说明"），兼容编号后有/无空格
_HEADING_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:\s+|(?=[^\d.\s]))")
# 匹配 Markdown 表格分隔行（如 "| --- | :--- |"），跨页缝合时用于剔除多余的重复分隔行
_MD_TABLE_SEP_RE = re.compile(r"\|[\s:\-|]+\|")


class CleanBlock(BaseModel):
    """标准化内容块：统一屏蔽 MinerU 4.x 与 2.x 的字段差异，作为后续流水线的唯一输入契约。"""

    block_type: str  # 块类型：title / text / table / code / image 等
    page_no: int = Field(ge=1)  # 起始物理页码（1-based，前端 PDF 跳转基准）
    page_end: int | None = None  # 若发生跨页缝合，记录结束物理页码供前端高亮跨页范围
    section_path: str = ""  # 章节面包屑（如 "1 普通短信发送 > 1.2参数定义"）
    content: str = ""  # 清洗/缝合后的文本内容；image 块则保存图注与脚注
    img_path: str | None = None  # table/image 关联的本地裁剪图路径（供 Day 23 VLM 读图）
    bbox: list[float] = Field(default_factory=list)  # 版面坐标框 [x0, y0, x1, y1]


class LoadedDocument(BaseModel):
    """文档级加载产物：打包全部标准块，并附带单页字数统计与空扫/加密 PDF 质量告警。"""

    doc_name: str  # 去除了 _middle / _content_list 后缀的规范文档名
    total_pages: int  # 原始 PDF 物理总页数（含空白页，防止算均字数虚高）
    avg_chars_per_page: float  # 平均每页有效字符数，用于识别扫描失败/加密 PDF
    quality_warning: str | None = None  # 低于阈值时的告警文案，正常文档为 None
    blocks: list[CleanBlock]  # 按阅读顺序排列的标准块列表


def _extract_text_items(raw: object) -> str:
    """兼容提取纯文本：MinerU 4.x 常给 dict 列表（含 content/text），2.x 常给 str 列表。"""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, dict):
                # 优先取 MinerU 4.x 的 content 字段，没有则回退兼容旧版的 text 字段
                txt = str(item.get("content", item.get("text", ""))).strip()
            else:
                txt = str(item).strip()
            if txt:
                parts.append(txt)
        return "\n".join(parts).strip()
    return str(raw).strip()


def _infer_heading_level(
    title_text: str,
    btype: str,
    blk: dict,
    heading_stack: dict[int, str],
) -> int:
    """推断标题逻辑层级（1~4），优先级：数字编号 > text_level > doc_title/空栈 > 栈顶+1。"""
    m = _HEADING_NUM_RE.match(title_text)
    if m:
        # 例："1" -> 0个点 -> 1级；"1.3.3" -> 2个点 -> 3级，封顶 4 级防目录过深
        lvl = min(4, m.group(1).count(".") + 1)
        reason = f"数字编号层级({m.group(1)!r})"
    elif isinstance(blk.get("text_level"), int):
        # 兼容 MinerU 2.x 扁平列表中通过 text_level 显式标记的标题深度
        lvl = min(4, max(1, int(blk["text_level"])))
        reason = f"text_level字段({blk['text_level']})"
    elif btype == "doc_title" or not heading_stack:
        # 文档总标题或当前还没建立任何祖先标题时，固定作为 1 级根标题
        lvl = 1
        reason = "doc_title或空栈"
    else:
        # 未编号子标题（如表格下的"提交失败"）：挂到当前最深层标题下面，防止覆盖同级编号标题
        lvl = min(4, max(heading_stack) + 1)
        reason = f"默认在当前栈顶{max(heading_stack)}+1"
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "      -> _infer_heading_level(title=%r, type=%r, text_level=%r, stack_keys=%s) "
            "=> level=%d [%s]",
            preview(title_text, 40),
            btype,
            blk.get("text_level"),
            sorted(heading_stack),
            lvl,
            reason,
        )
    return lvl


def _merge_markdown_table(prev_content: str, cont_body: str) -> str:
    """缝合跨页 Markdown 表格片段：剔除续页误带的分隔行（| --- |），拼成一张合法完整表。"""
    kept_lines: list[str] = []
    dropped_seps = 0
    for line in cont_body.strip().splitlines():
        stripped = line.strip()
        # 跨页续表有时会自带一行 "| --- | --- |" 分隔符，若不丢弃会把 Markdown 表断成两半
        if stripped and _MD_TABLE_SEP_RE.fullmatch(stripped) and "---" in stripped:
            dropped_seps += 1
            continue
        if stripped:
            kept_lines.append(line.rstrip())
    merged = (
        prev_content.rstrip()
        if not kept_lines
        else f"{prev_content.rstrip()}\n" + "\n".join(kept_lines)
    )
    if logger.isEnabledFor(logging.DEBUG):
        prev_tail = prev_content.rstrip()[-60:]
        logger.debug(
            "      -> _merge_markdown_table(prev_tail=%r, cont_body=%r) "
            "=> 丢弃重复分隔行=%d, 保留行=%d, 输出总长=%d字, tail=%r",
            preview(prev_tail, 60),
            preview(cont_body, 80),
            dropped_seps,
            len(kept_lines),
            len(merged),
            preview(merged[-60:], 60),
        )
    return merged


def _stitch_text(prev_text: str, cont_text: str) -> str:
    """缝合跨页正文片段：中文直接无缝拼接，英文/数字/下划线边界自动补一个空格防粘词。"""
    left = prev_text.rstrip()
    right = cont_text.lstrip()
    if not left:
        rule, joined = "前段为空", right
    elif not right:
        rule, joined = "后段为空", left
    elif left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        # 例：上页结尾 "need" + 下页开头 "status" 或英文单词边界，补空格防粘连
        rule, joined = "英文/数字边界补空格", f"{left} {right}"
    elif left[-1] == "_" and right[0].isascii() and right[0].isalnum():
        rule, joined = "下划线+英文补空格", f"{left} {right}"
    else:
        # 中文之间跨页接续不应插入多余空格（否则会破坏分词与关键词匹配）
        rule, joined = "中文无缝直连", f"{left}{right}"
    if logger.isEnabledFor(logging.DEBUG):
        seam_l = left[-25:]
        seam_r = right[:25]
        out_seam = joined[max(0, len(left) - 25) : len(left) + 26]
        logger.debug(
            "      -> _stitch_text(left_tail=%r, right_head=%r) "
            "=> 规则=[%s], 缝合处=%r",
            preview(seam_l, 30),
            preview(seam_r, 30),
            rule,
            preview(out_seam, 60),
        )
    return joined


def _resolve_total_pages(data: object, page_block_pairs: list[tuple[int, dict]]) -> int:
    """按三级兜底解析物理总页数：metadata -> len(pages) -> max(page_idx)+1。

    保留真实物理总页数（含空白页）非常关键，否则空扫 PDF 会因分母变小而逃过低字数告警。
    """
    if isinstance(data, dict):
        meta_pages = data.get("metadata", {}).get("document", {}).get("page_count")
        if isinstance(meta_pages, int) and meta_pages > 0:
            total, src = meta_pages, "metadata.document.page_count"
        elif isinstance(data.get("pages"), list):
            total, src = len(data["pages"]), "len(pages)"
        elif not page_block_pairs:
            total, src = 0, "空输入=0"
        else:
            total, src = max(p_idx for p_idx, _ in page_block_pairs) + 1, "max(page_idx)+1"
    elif not page_block_pairs:
        total, src = 0, "空输入=0"
    else:
        total, src = max(p_idx for p_idx, _ in page_block_pairs) + 1, "max(page_idx)+1"
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("  [1.2] _resolve_total_pages() => total_pages=%d (来源: %s)", total, src)
    return total


def load_mineru_json(
    json_path: Path,
    *,
    watermark_pattern: str | None = None,
    min_chars_per_page: float = 50.0,
) -> LoadedDocument:
    """Load MinerU 4.x (pages -> blocks) or legacy 2.x list JSON into CleanBlock records."""
    debug = logger.isEnabledFor(logging.DEBUG)
    if debug:
        logger.debug("=" * 88)
        logger.debug(
            "[Phase 1] mineru_loader.load_mineru_json() | 输入: json_path=%s, "
            "watermark_pattern=%r, min_chars_per_page=%s",
            json_path,
            watermark_pattern,
            min_chars_per_page,
        )

    data = json.loads(json_path.read_text(encoding="utf-8"))
    # image_source/img_path 是相对 JSON 所在目录的相对路径，用 base_dir 还原为绝对路径
    base_dir = json_path.parent
    wm_re = re.compile(watermark_pattern) if watermark_pattern else None

    # ---- 步骤 1.0：统一摊平 MinerU 4.x (pages->blocks) 与 2.x (list) 为 (page_idx, blk) ----
    page_block_pairs: list[tuple[int, dict]] = []
    if isinstance(data, dict) and isinstance(data.get("pages"), list):
        for page in data["pages"]:
            p_idx = int(page.get("page_idx", 0))
            for blk in page.get("blocks", []):
                page_block_pairs.append((p_idx, blk))
        if debug:
            logger.debug(
                "  [1.0 格式识别] 命中 MinerU 4.x (pages -> blocks), 共 %d 页, %d 个原始块",
                len(data["pages"]),
                len(page_block_pairs),
            )
    elif isinstance(data, list):
        for blk in data:
            page_block_pairs.append((int(blk.get("page_idx", 0)), blk))
        if debug:
            logger.debug(
                "  [1.0 格式识别] 命中 MinerU 2.x 扁平列表 (content_list), 共 %d 个原始块",
                len(page_block_pairs),
            )
    else:
        # 常见误操作：传入了 MinerU 的 middle.json / model.json，这里明确打印 top_keys 方便排查
        keys = list(data.keys())[:10] if isinstance(data, dict) else []
        logger.warning(
            "  [1.0 格式识别] 未识别的 JSON 根结构! type=%s, top_keys=%s "
            "（若误传 middle.json/model.json，会导致提取 0 个块）",
            type(data).__name__,
            keys,
        )

    # heading_stack 维护当前有效祖先标题，键是层级(1..4)，值是标题文本
    heading_stack: dict[int, str] = {}
    blocks: list[CleanBlock] = []
    total_chars = 0
    skipped_count = 0
    stitched_table_count = 0
    stitched_text_count = 0

    # ---- 步骤 1.1：按阅读顺序逐块清洗、更新章节栈与缝合跨页内容 ----
    for raw_idx, (page_idx, blk) in enumerate(page_block_pairs):
        btype = str(blk.get("type", "text"))
        # MinerU JSON 的 page_idx 从 0 开始；转成人类与 PDF 阅读器通用的 1-based 页码
        page_no = page_idx + 1
        if btype in SKIP_BLOCK_TYPES:
            skipped_count += 1
            if debug:
                raw_sample = _extract_text_items(
                    blk.get("content", blk.get("text"))
                )
                logger.debug(
                    "  [1.1 跳过杂项] raw#%d p.%d type=%r -> 命中 SKIP_BLOCK_TYPES 丢弃 | "
                    "原内容=%r",
                    raw_idx,
                    page_no,
                    btype,
                    preview(raw_sample, 80),
                )
            continue

        bbox = [float(v) for v in blk.get("bbox", [])]

        # 标题分支：MinerU 2.x 有时会把标题标成 type="text" + text_level=N，一并纳入
        if btype in TITLE_BLOCK_TYPES or (
            btype == "text" and isinstance(blk.get("text_level"), int)
        ):
            title_txt = _extract_text_items(blk.get("content", blk.get("text")))
            if title_txt:
                before_stack = dict(heading_stack) if debug else {}
                lvl = _infer_heading_level(title_txt, btype, blk, heading_stack)
                heading_stack[lvl] = title_txt
                # 关键守卫：切到更高级/平级标题时清空所有更深层旧子标题，防止面包屑串章节
                popped_keys = [k for k in heading_stack if k > lvl]
                for deeper in popped_keys:
                    del heading_stack[deeper]
                total_chars += len(title_txt)
                sec_path = " > ".join(heading_stack[k] for k in sorted(heading_stack))
                blocks.append(
                    CleanBlock(
                        block_type="title",
                        page_no=page_no,
                        section_path=sec_path,
                        content=title_txt,
                        bbox=bbox,
                    )
                )
                if debug:
                    logger.debug(
                        "  [1.1 标题入栈] raw#%d p.%d type=%r -> CleanBlock#%d(type='title') | "
                        "heading_stack: %s -> %s (弹出更深层=%s) | "
                        "section_path=%r | bbox=%s | content=%r",
                        raw_idx,
                        page_no,
                        btype,
                        len(blocks) - 1,
                        before_stack,
                        heading_stack,
                        popped_keys,
                        sec_path,
                        short_bbox(bbox),
                        preview(title_txt, 80),
                    )
            continue

        # 以下非标题块共用当前最新章节面包屑
        sec_path = " > ".join(heading_stack[k] for k in sorted(heading_stack))

        # 表格分支：同时兼容 4.x (captions/content/footnotes) 与 2.x (table_caption/body/footnote)
        if btype == "table":
            cap = _extract_text_items(blk.get("captions") or blk.get("table_caption"))
            body = _extract_text_items(blk.get("content") or blk.get("table_body"))
            foot = _extract_text_items(blk.get("footnotes") or blk.get("table_footnote"))
            img_rel = blk.get("image_source") or blk.get("img_path")
            img_path = str((base_dir / str(img_rel)).as_posix()) if img_rel else None

            # 若 MinerU 标记该表是上一块的跨页续表，直接并回上一张表并刷新 page_end
            if blk.get("continues_prev") is True and blocks and blocks[-1].block_type == "table":
                if debug:
                    logger.debug(
                        "  [1.1 跨页表格缝合] raw#%d p.%d type='table' continues_prev=True -> "
                        "并入 CleanBlock#%d (p.%d -> p.%d) | cap=%r | body=%d字 %r | foot=%r",
                        raw_idx,
                        page_no,
                        len(blocks) - 1,
                        blocks[-1].page_no,
                        page_no,
                        preview(cap, 40),
                        len(body),
                        preview(body, 80),
                        preview(foot, 40),
                    )
                merged = _merge_markdown_table(blocks[-1].content, body)
                if foot:
                    merged = f"{merged}\n{foot}".strip()
                blocks[-1].content = merged
                blocks[-1].page_end = page_no
                total_chars += len(body)
                stitched_table_count += 1
                continue

            content = "\n".join(part for part in (cap, body, foot) if part)
            total_chars += len(body)
            blocks.append(
                CleanBlock(
                    block_type="table",
                    page_no=page_no,
                    section_path=sec_path,
                    content=content,
                    img_path=img_path,
                    bbox=bbox,
                )
            )
            if debug:
                logger.debug(
                    "  [1.1 表格输出] raw#%d p.%d type='table' continues_prev=%s -> "
                    "CleanBlock#%d(type='table') | section_path=%r | cap=%r | body=%d字 | "
                    "foot=%r | img_path=%r | bbox=%s | content=%r",
                    raw_idx,
                    page_no,
                    blk.get("continues_prev"),
                    len(blocks) - 1,
                    sec_path,
                    preview(cap, 40),
                    len(body),
                    preview(foot, 40),
                    img_path,
                    short_bbox(bbox),
                    preview(content),
                )
            continue

        # 图片分支：当前文本 RAG 阶段无法理解图片内容，先保留占位元数据留给 Day 23 VLM 读图回填
        if btype == "image":
            cap = _extract_text_items(
                blk.get("captions") or blk.get("img_caption") or blk.get("image_caption")
            )
            foot = _extract_text_items(
                blk.get("footnotes") or blk.get("img_footnote") or blk.get("image_footnote")
            )
            content = "\n".join(part for part in (cap, foot) if part)
            img_rel = blk.get("image_source") or blk.get("img_path")
            img_path = str((base_dir / str(img_rel)).as_posix()) if img_rel else None
            total_chars += len(content)
            blocks.append(
                CleanBlock(
                    block_type="image",
                    page_no=page_no,
                    section_path=sec_path,
                    content=content,
                    img_path=img_path,
                    bbox=bbox,
                )
            )
            if debug:
                logger.debug(
                    "  [1.1 图片占位] raw#%d p.%d type='image' -> CleanBlock#%d(type='image') | "
                    "保留给 Day 23 VLM，Day 15 文本切分器会跳过 | section_path=%r | "
                    "cap/foot=%r | img_path=%r | bbox=%s",
                    raw_idx,
                    page_no,
                    len(blocks) - 1,
                    sec_path,
                    preview(content, 80),
                    img_path,
                    short_bbox(bbox),
                )
            continue

        # 正文 / 代码 / 其他文本块分支：按需执行水印正则清洗，并丢弃洗完变空的垃圾块
        raw_txt = _extract_text_items(blk.get("content", blk.get("text")))
        txt = wm_re.sub("", raw_txt).strip() if wm_re else raw_txt
        if debug and wm_re and txt != raw_txt:
            logger.debug(
                "  [1.1 水印清洗] raw#%d p.%d 命中正则=%r | %d字 -> %d字",
                raw_idx,
                page_no,
                watermark_pattern,
                len(raw_txt),
                len(txt),
            )
        if not txt:
            if debug:
                logger.debug(
                    "  [1.1 跳过空块] raw#%d p.%d type=%r -> 提取文本为空，丢弃",
                    raw_idx,
                    page_no,
                    btype,
                )
            continue

        # 若正文标记为跨页续段且紧邻上一个 text 块，直接缝合避免一句话被分页腰斩
        if btype == "text" and blk.get("continues_prev") is True and blocks:
            if blocks[-1].block_type == "text":
                if debug:
                    logger.debug(
                        "  [1.1 跨页正文缝合] raw#%d p.%d type='text' continues_prev=True -> "
                        "并入 CleanBlock#%d (p.%d -> p.%d) | 新增=%d字 %r",
                        raw_idx,
                        page_no,
                        len(blocks) - 1,
                        blocks[-1].page_no,
                        page_no,
                        len(txt),
                        preview(txt, 80),
                    )
                blocks[-1].content = _stitch_text(blocks[-1].content, txt)
                blocks[-1].page_end = page_no
                total_chars += len(txt)
                stitched_text_count += 1
                continue

        total_chars += len(txt)
        blocks.append(
            CleanBlock(
                block_type=btype,
                page_no=page_no,
                section_path=sec_path,
                content=txt,
                bbox=bbox,
            )
        )
        if debug:
            logger.debug(
                "  [1.1 文本/代码输出] raw#%d p.%d type=%r -> CleanBlock#%d(type=%r) | "
                "section_path=%r | bbox=%s | %d字 | content=%r",
                raw_idx,
                page_no,
                btype,
                len(blocks) - 1,
                btype,
                sec_path,
                short_bbox(bbox),
                len(txt),
                preview(txt),
            )

    # ---- 步骤 1.2：计算单页均值字符数，兜底拦截空扫件 / 加密 PDF ----
    total_pages = _resolve_total_pages(data, page_block_pairs)
    avg_chars = round(total_chars / total_pages, 1) if total_pages else 0.0
    warn = (
        f"单页均值仅 {avg_chars} 字符（<{min_chars_per_page}），疑似空扫/加密PDF"
        if total_pages > 0 and avg_chars < min_chars_per_page
        else None
    )

    doc = LoadedDocument(
        doc_name=json_path.stem.replace("_middle", "").replace("_content_list", ""),
        total_pages=total_pages,
        avg_chars_per_page=avg_chars,
        quality_warning=warn,
        blocks=blocks,
    )
    if debug:
        type_counts = dict(Counter(b.block_type for b in blocks))
        logger.debug(
            "[Phase 1 完成] 输出 LoadedDocument | doc_name=%r, total_pages=%d, "
            "avg_chars_per_page=%.1f, quality_warning=%r, "
            "原始块=%d -> 输出CleanBlock=%d (跳过杂项=%d, 跨页表缝合=%d, 跨页文缝合=%d), "
            "类型分布=%s",
            doc.doc_name,
            doc.total_pages,
            doc.avg_chars_per_page,
            doc.quality_warning,
            len(page_block_pairs),
            len(blocks),
            skipped_count,
            stitched_table_count,
            stitched_text_count,
            type_counts,
        )
    return doc
