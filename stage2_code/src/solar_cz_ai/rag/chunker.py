"""Phase 2｜结构感知两级父子切分器（Parent-Child Chunker）。

数据流位置：
  LoadedDocument（Phase 1 输出的 CleanBlock 列表）或纯 Markdown 文本
    -> Step 2.1 _group_parents：向上按章节/表格聚出大块 ParentChunk（保完整上下文，不算向量）
    -> Step 2.2 _split_parent_to_children：扣掉检索头预算，向下切出精准小块：
       * table -> split_table_with_header（按行拆片并自动复刻表头）
       * code  -> recursive_split_text(overlap=0)（代码块不做重叠）
       * text  -> recursive_split_text(overlap=child_overlap_tokens)（滑动窗口保因果衔接）
    -> Step 2.3 拼装 ChildChunk：注入 [文档 | 章节] 检索头生成 embedding_text、
       生成确定性 uuid5（保障重跑幂等 upsert）、冗余下沉二维 RBAC 权限字段
    -> 输出 ChunkingResult，供 Day 16 写入全文表（parents）与 Qdrant 向量库（children）。
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache

from solar_cz_ai.rag._trace import preview, short_bbox
from solar_cz_ai.rag.mineru_loader import CleanBlock, LoadedDocument
from solar_cz_ai.schemas.rag_chunk import (
    ChildChunk,
    ChunkingResult,
    DocAccessMeta,
    ParentChunk,
    make_deterministic_uuid,
)

logger = logging.getLogger(__name__)

# 递归语义切分的分隔符优先级：先保段落与完整句，实在超长再退到分句、逗号、空格
SEPARATORS: tuple[str, ...] = (
    "\n\n",  # 空行段落（最优先，避免拆散完整自然段）
    "\n",    # 单行换行
    "。",    # 中文句号
    "；",    # 中文分号
    "！",    # 中文感叹号
    "？",    # 中文问号
    ". ",    # 英文句号+空格（带空格防止误切版本号/小数点如 1.3.3 或 98.5）
    "; ",    # 英文分号+空格
    "，",    # 中文逗号
    ", ",    # 英文逗号+空格
    " ",     # 空格（最后一级语义分隔，再切不动就退化为字符步长硬切）
)
# 匹配 Markdown 1~6 级标题（如 "## 2.1 复投阶段"）
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# 匹配围栏代码块开闭标记（至少 3 个反引号或波浪号）
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
# 匹配 HTML 表格的完整 <tr>...</tr> 行（DOTALL 允许单元格内容跨多行）
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
# 离线降级分词估算正则：每 1~4 个英文/数字字符算 1 token，每个汉字/标点各算 1 token
_FALLBACK_TOK_RE = re.compile(r"[A-Za-z0-9_]{1,4}|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]")


@lru_cache(maxsize=1)
def _get_tiktoken_enc() -> object | None:
    """单例缓存 tiktoken 编码器：避免每次 count_tokens 都重新加载 BPE 词表文件。"""
    try:
        import tiktoken  # type: ignore[import-not-found]

        return tiktoken.get_encoding("o200k_base")
    except Exception:
        # 两种情况会走这里：1) 当前虚拟环境未安装 tiktoken；
        # 2) 客户内网无外网且未预置 TIKTOKEN_CACHE_DIR。静默降级防主流程崩溃。
        return None


def count_tokens(text: str) -> int:
    """优先使用 tiktoken 精确计数；未安装或离线无词表缓存时自动降级到正则分词估算。"""
    if not text:
        return 0
    enc = _get_tiktoken_enc()
    if enc is not None:
        return len(enc.encode(text))  # type: ignore[attr-defined]
    return len(_FALLBACK_TOK_RE.findall(text))


def _merge_bbox(a: list[float], b: list[float]) -> list[float]:
    """合并同一页内连续段落的坐标框，取能包住两段文字的最小外接矩形 [x0, y0, x1, y1]。"""
    if len(a) == 4 and len(b) == 4:
        # 左上角取较小值、右下角取较大值，保证前端 PDF 高亮框完整覆盖合并后的全部段落
        merged = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "        -> _merge_bbox(a=%s, b=%s) => merged=%s",
                short_bbox(a),
                short_bbox(b),
                short_bbox(merged),
            )
        return merged
    return list(a or b)


def parse_markdown_to_blocks(md_text: str) -> list[CleanBlock]:
    """手写 Markdown 状态机：护住围栏代码块内的 # 注释，识别标题栈、表格与正文。

    用于纯 Markdown 输入（无 MinerU PDF 坐标时统一转为 page_no=1 的 CleanBlock 走同一套切分器）。
    """
    blocks: list[CleanBlock] = []
    heading_stack: dict[int, str] = {}
    lines = md_text.splitlines()
    i, n = 0, len(lines)
    # in_fence / fence_marker：围栏开关与起始标记，防止 ``` 内部的 # 注释被误判为 Markdown 标题
    in_fence, fence_marker = False, ""
    code_buf: list[str] = []
    para_buf: list[str] = []

    def cur_sec() -> str:
        return " > ".join(heading_stack[k] for k in sorted(heading_stack))

    def flush_para() -> None:
        """在切换块类型（标题/表格/代码/空行）前结算累积的正文段落，保证阅读顺序不乱。"""
        txt = "\n".join(para_buf).strip()
        para_buf.clear()
        if txt:
            blocks.append(
                CleanBlock(block_type="text", page_no=1, section_path=cur_sec(), content=txt)
            )

    while i < n:
        line = lines[i]
        stripped = line.strip()
        fence_m = _FENCE_RE.match(stripped)
        if fence_m:
            marker = fence_m.group(1)
            if not in_fence:
                # 进入 ``` / ~~~ 代码围栏：先把前面累积的正文落块，再开启围栏保护
                flush_para()
                in_fence, fence_marker = True, marker
                code_buf = [line]
            elif stripped.startswith(fence_marker[0] * len(fence_marker)):
                # 遇到配对结束围栏（字符类型相同且长度>=起始围栏）：整段输出为 code 块并关闭保护
                code_buf.append(line)
                blocks.append(
                    CleanBlock(
                        block_type="code",
                        page_no=1,
                        section_path=cur_sec(),
                        content="\n".join(code_buf),
                    )
                )
                code_buf.clear()
                in_fence, fence_marker = False, ""
            else:
                # 围栏内嵌套了不同种类的标记（如 ``` 内写了 ~~~），视为普通代码行保留
                code_buf.append(line)
            i += 1
            continue

        if in_fence:
            # 围栏内部原样保留（防止代码里的 # 注释被误判为 Markdown 标题）
            code_buf.append(line)
            i += 1
            continue

        hm = _HEADING_RE.match(line)
        if hm:
            flush_para()
            lvl = len(hm.group(1))
            title_txt = hm.group(2).strip()
            heading_stack[lvl] = title_txt
            # 切到平级或更高级标题时，清掉所有更深层级的旧子标题，防止面包屑串台
            for deeper in [k for k in heading_stack if k > lvl]:
                del heading_stack[deeper]
            blocks.append(
                CleanBlock(block_type="title", page_no=1, section_path=cur_sec(), content=title_txt)
            )
            i += 1
            continue

        # HTML 表格块（MinerU 对合并单元格表格常输出 <table>...</table>）：整表吞入直到 </table>
        if "<table" in stripped.lower():
            flush_para()
            tbl_lines = [line]
            while i + 1 < n and "</table>" not in lines[i].lower():
                i += 1
                tbl_lines.append(lines[i])
            blocks.append(
                CleanBlock(
                    block_type="table",
                    page_no=1,
                    section_path=cur_sec(),
                    content="\n".join(tbl_lines).strip(),
                )
            )
            i += 1
            continue

        # Markdown 管道表格块：表头行以 | 开头，且紧随一行包含 | 和 - 的分隔行
        if (
            stripped.startswith("|")
            and i + 1 < n
            and "|" in lines[i + 1]
            and "-" in lines[i + 1]
        ):
            flush_para()
            tbl_lines = [line, lines[i + 1]]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            blocks.append(
                CleanBlock(
                    block_type="table",
                    page_no=1,
                    section_path=cur_sec(),
                    content="\n".join(tbl_lines).strip(),
                )
            )
            continue

        # 空行触发正文段落结算，其余普通行继续攒入当前段落缓冲
        if not stripped:
            flush_para()
        else:
            para_buf.append(line)
        i += 1

    # 文件末尾若仍有未闭合的代码围栏（异常 Markdown），兜底落块不丢内容
    if code_buf:
        blocks.append(
            CleanBlock(
                block_type="code",
                page_no=1,
                section_path=cur_sec(),
                content="\n".join(code_buf),
            )
        )
    flush_para()
    return blocks


def _split_to_atoms(text: str, max_tokens: int, sep_idx: int = 0) -> list[str]:
    """第一阶段：按分隔符优先级把超长文本逐级拆成都不超过 max_tokens 的语义原子片段。

    设计思路：拆出来的"原子"是后续滑动窗口打包的最小不可再分单位。
    """
    text = text.strip()
    if not text:
        return []
    tok = count_tokens(text)
    if tok <= max_tokens:
        # 基准情况：当前片段已经放得下预算，直接返回不再继续拆细
        return [text]
    if sep_idx >= len(SEPARATORS):
        # 所有语义标点都切不动（如超长序列号/Base64），按 token/字符比例估算步长硬切兜底
        step = max(20, int(len(text) * max_tokens / max(1, tok)) - 2)
        hard_pieces = [text[j : j + step] for j in range(0, len(text), step)]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "          -> _split_to_atoms(硬切兜底 step=%d) | 输入=%d字/%d tok > max=%d "
                "=> %d 片 | preview=%r",
                step,
                len(text),
                tok,
                max_tokens,
                len(hard_pieces),
                preview(text, 60),
            )
        return hard_pieces

    sep = SEPARATORS[sep_idx]
    raw_parts = text.split(sep)
    # 关键防爆栈守卫：未切出多段（含仅末尾带 1 个分隔符的情况）必须跳到下一级更细分隔符
    if len(raw_parts) <= 1:
        return _split_to_atoms(text, max_tokens, sep_idx + 1)

    atoms: list[str] = []
    for idx, part in enumerate(raw_parts):
        # 把句号、分号等非空白标点粘回前一句末尾，保住原句语气与边界（空白分隔符无需粘回）
        piece = f"{part}{sep}" if idx < len(raw_parts) - 1 and sep.strip() else part
        piece = piece.strip()
        if not piece:
            continue
        if count_tokens(piece) <= max_tokens:
            atoms.append(piece)
        else:
            # 某一段仍超预算 -> 递归降级到下一级更细分隔符（sep_idx + 1）继续拆
            atoms.extend(_split_to_atoms(piece, max_tokens, sep_idx + 1))
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "          -> _split_to_atoms(sep=%r, depth=%d) | 原始拆分=%d 段 "
            "=> 产出原子=%d 个 (输入=%d tok > max=%d)",
            sep,
            sep_idx,
            len(raw_parts),
            len(atoms),
            tok,
            max_tokens,
        )
    return atoms


def recursive_split_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """第二阶段：滑动窗口打包语义原子，并通过双重约束保留 Overlap 上下文。"""
    debug = logger.isEnabledFor(logging.DEBUG)
    if debug:
        logger.debug(
            "        [recursive_split_text] 输入: %d字 / %d tok, max_tokens=%d, "
            "overlap_tokens=%d | preview=%r",
            len(text),
            count_tokens(text),
            max_tokens,
            overlap_tokens,
            preview(text, 80),
        )
    atoms = _split_to_atoms(text, max_tokens)
    if not atoms:
        if debug:
            logger.debug("        [recursive_split_text] 输出: 0 个切片（空文本）")
        return []
    if debug:
        logger.debug("          语义原子清单 (共 %d 个):", len(atoms))
        for a_idx, atom in enumerate(atoms):
            logger.debug(
                "            atom#%d (%d tok): %r",
                a_idx,
                count_tokens(atom),
                preview(atom, 70),
            )
    chunks: list[str] = []
    # win 是当前滑动窗口里累积的语义原子；每次满窗输出后从左侧出队，仅留一小段尾巴作 Overlap
    win: list[str] = []
    for atom in atoms:
        # 原子本身含换行时用 \n 拼回（保留代码/多行缩进），否则用空格串联句子
        candidate = "\n".join([*win, atom]) if "\n" in atom else " ".join([*win, atom])
        if win and count_tokens(candidate) > max_tokens:
            # 加上新 atom 就超预算了 -> 先把当前窗口 win 结算成一个完整切片
            emitted = "\n".join(win) if any("\n" in x for x in win) else " ".join(win)
            chunks.append(emitted)
            if debug:
                logger.debug(
                    "          [窗口满输出] slice#%d (%d tok): %r",
                    len(chunks) - 1,
                    count_tokens(emitted),
                    preview(emitted, 90),
                )
            # 双重出队条件：
            #   1) 把残留尾巴压到 overlap_tokens 以内（避免复读机式大面积重叠膨胀向量库）
            #   2) 确保残留尾巴 + 即将入队的新 atom 仍不超过 max_tokens（避免下一片一出来就超限）
            popped_count = 0
            while win and (
                count_tokens(" ".join(win)) > overlap_tokens
                or count_tokens(" ".join([*win, atom])) > max_tokens
            ):
                win.pop(0)
                popped_count += 1
            if debug:
                ov_str = " ".join(win)
                logger.debug(
                    "          [Overlap 出队] 弹出 %d 个原子, 保留 %d 个重叠原子 "
                    "(%d/%d tok): %r",
                    popped_count,
                    len(win),
                    count_tokens(ov_str),
                    overlap_tokens,
                    preview(ov_str, 80),
                )
        win.append(atom)
    if win:
        # 收口最后一批未触发溢出的尾窗原子
        emitted = "\n".join(win) if any("\n" in x for x in win) else " ".join(win)
        chunks.append(emitted)
        if debug:
            logger.debug(
                "          [尾窗收口输出] slice#%d (%d tok): %r",
                len(chunks) - 1,
                count_tokens(emitted),
                preview(emitted, 90),
            )
    if debug:
        logger.debug("        [recursive_split_text] 输出共 %d 个切片", len(chunks))
    return chunks


def _pack_table_rows(
    rows: list[str],
    max_tokens: int,
    *,
    render: Callable[[list[str]], str],
) -> list[str]:
    """按完整数据行贪心打包表格分片，每批都通过 render 回调函数自动拼回表题与表头。

    这样做的好处：即使第 10~15 行被单独召回，LLM 依然能看到列名，不会张冠李戴。
    """
    debug = logger.isEnabledFor(logging.DEBUG)
    pieces: list[str] = []
    batch: list[str] = []
    for row in rows:
        # 用 render 算出"加上当前行 + 表头前缀"后的真实总 token 数，严防表头挤爆预算
        candidate = render([*batch, row])
        if batch and count_tokens(candidate) > max_tokens:
            piece = render(batch)
            pieces.append(piece)
            if debug:
                logger.debug(
                    "          [_pack_table_rows] 输出表片#%d | 数据行=%d | %d tok | preview=%r",
                    len(pieces) - 1,
                    len(batch),
                    count_tokens(piece),
                    preview(piece, 100),
                )
            # 新起一片从当前 row 开始（表格分片不做数据行 Overlap，改用表头复刻保持语义完整）
            batch = [row]
        else:
            batch.append(row)
    if batch:
        piece = render(batch)
        pieces.append(piece)
        if debug:
            logger.debug(
                "          [_pack_table_rows] 输出表片#%d (尾片) | 数据行=%d | %d tok | preview=%r",
                len(pieces) - 1,
                len(batch),
                count_tokens(piece),
                preview(piece, 100),
            )
    return pieces


def split_table_with_header(table_text: str, max_tokens: int) -> list[str]:
    """超长表格分片时每片自动复刻表头，兼容 Markdown 管道表与 MinerU HTML <table>。"""
    debug = logger.isEnabledFor(logging.DEBUG)
    tok = count_tokens(table_text)
    if debug:
        logger.debug(
            "        [split_table_with_header] 输入: %d字 / %d tok, max_tokens=%d | preview=%r",
            len(table_text),
            tok,
            max_tokens,
            preview(table_text, 80),
        )
    if tok <= max_tokens:
        # 整表放得下预算 -> 不拆分，原样保住完整表格结构
        if debug:
            logger.debug(
                "          [表格未超预算] 直接整表输出 1 片 (%d <= %d tok)", tok, max_tokens
            )
        return [table_text]

    # 分支 A：MinerU 输出的 HTML <table>（通常含合并单元格），按 <tr> 完整行切分并复刻首行表头
    if "<table" in table_text.lower():
        prefix = table_text[: table_text.lower().find("<table")].strip()
        rows = _TR_RE.findall(table_text)
        if len(rows) > 1:
            hdr, data_rows = rows[0], rows[1:]
            if debug:
                logger.debug(
                    "          [HTML 表格超预算按 <tr> 拆片] prefix=%r | 表头=%r | 数据行=%d",
                    preview(prefix, 40),
                    preview(hdr, 60),
                    len(data_rows),
                )
            return _pack_table_rows(
                data_rows,
                max_tokens,
                render=lambda batch: (
                    f"{prefix}\n<table>{hdr}{''.join(batch)}</table>".strip()
                ),
            )

    # 分支 B：Markdown 管道表，保留表题说明 prefix + 表头行 + 分隔行(| --- |)作为固定前缀
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    pipe_idx = next((idx for idx, ln in enumerate(lines) if ln.strip().startswith("|")), -1)
    if pipe_idx != -1 and pipe_idx + 2 < len(lines):
        # 保留表前的文字说明，并把表头行 + 分隔行一起作为每片固定前缀
        prefix = "\n".join(lines[:pipe_idx]).strip()
        hdr_block = "\n".join(lines[pipe_idx : pipe_idx + 2])
        data_rows = lines[pipe_idx + 2 :]
        if debug:
            logger.debug(
                "          [Markdown 表格超预算按行拆片] prefix=%r | 表头=%r | 数据行=%d",
                preview(prefix, 40),
                preview(hdr_block, 60),
                len(data_rows),
            )
        return _pack_table_rows(
            data_rows,
            max_tokens,
            render=lambda batch: (
                f"{prefix}\n{hdr_block}\n" + "\n".join(batch)
                if prefix
                else f"{hdr_block}\n" + "\n".join(batch)
            ),
        )

    # 分支 C：既非标准 HTML 表也非 Markdown 管道表 -> 退化为无重叠递归文本切分兜底
    if debug:
        logger.debug("          [非标准表格 -> 退化调用 recursive_split_text(overlap_tokens=0)]")
    return recursive_split_text(table_text, max_tokens=max_tokens, overlap_tokens=0)


class ParentChildChunker:
    """企业级两级父子切分器：Parent 喂大模型保上下文，Child 算向量保高精度与页码溯源。"""

    def __init__(
        self,
        parent_max_tokens: int = 1200,
        child_max_tokens: int = 300,
        child_overlap_tokens: int = 50,
    ) -> None:
        self.parent_max_tokens = parent_max_tokens
        self.child_max_tokens = child_max_tokens
        self.child_overlap_tokens = child_overlap_tokens

    def chunk_loaded_doc(self, doc: LoadedDocument, meta: DocAccessMeta) -> ChunkingResult:
        return self.chunk_blocks(doc.blocks, meta)

    def chunk_markdown(self, md_text: str, meta: DocAccessMeta) -> ChunkingResult:
        return self.chunk_blocks(parse_markdown_to_blocks(md_text), meta)

    def chunk_blocks(self, blocks: list[CleanBlock], meta: DocAccessMeta) -> ChunkingResult:
        debug = logger.isEnabledFor(logging.DEBUG)
        if debug:
            tok_backend = (
                "tiktoken(o200k_base)"
                if _get_tiktoken_enc() is not None
                else "离线正则降级 _FALLBACK_TOK_RE"
            )
            logger.debug("=" * 88)
            logger.debug(
                "[Phase 2] ParentChildChunker.chunk_blocks() | 输入: blocks=%d 个 | "
                "meta=(doc_id=%r, source_file=%r, department=%r, clearance_level=%r -> rank=%d, "
                "workshop_scope=%r) | 预算=(parent_max=%d, child_max=%d, overlap=%d) | "
                "分词器=%s",
                len(blocks),
                meta.doc_id,
                meta.source_file,
                meta.department,
                meta.clearance_level,
                meta.clearance_rank,
                meta.workshop_scope,
                self.parent_max_tokens,
                self.child_max_tokens,
                self.child_overlap_tokens,
                tok_backend,
            )

        # Step 2.1：向上聚合父组（保完整章节 / 整张表格作为 LLM 阅读的上下文单位）
        grouped_parents = self._group_parents(blocks)
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        child_idx = 0

        for p_idx, (p_type, sec_path, p_blocks) in enumerate(grouped_parents):
            raw_text = "\n\n".join(b.content for b in p_blocks if b.content.strip())
            # 结束页码优先取 Day 14 跨页缝合得到的 page_end，确保单张跨页表也算出完整跨度
            start_pages = [b.page_no for b in p_blocks]
            end_pages = [b.page_end or b.page_no for b in p_blocks]
            # 确定性 uuid5：文档重跑灌库时生成相同 parent_id，配合 upsert 避免产生重复脏数据
            parent_key = f"{meta.doc_id}:p:{p_idx}:{sec_path}"
            parent_id = make_deterministic_uuid(parent_key)
            # ParentChunk 不算向量，仅存全文表；权限字段一并冗余下沉方便审计与直查
            parent = ParentChunk(
                parent_id=parent_id,
                doc_id=meta.doc_id,
                source_file=meta.source_file,
                parent_index=p_idx,
                section_path=sec_path,
                block_type=p_type,  # type: ignore[arg-type]
                page_span=(min(start_pages), max(end_pages)),
                raw_text=raw_text,
                token_count=count_tokens(raw_text),
                department=meta.department,
                clearance_level=meta.clearance_level,
                clearance_rank=meta.clearance_rank,
                workshop_scope=meta.workshop_scope,
            )
            parents.append(parent)
            if debug:
                logger.debug("-" * 80)
                logger.debug(
                    "  [Step 2.2] ParentGroup#%d | make_deterministic_uuid(%r) => %s",
                    p_idx,
                    parent_key,
                    parent_id,
                )
                logger.debug(
                    "    输出 ParentChunk#%d: block_type=%r, page_span=%s, token_count=%d, "
                    "section_path=%r, clearance=%s(rank=%d), workshop=%s, raw_text=%r",
                    p_idx,
                    parent.block_type,
                    parent.page_span,
                    parent.token_count,
                    parent.section_path,
                    parent.clearance_level,
                    parent.clearance_rank,
                    parent.workshop_scope,
                    preview(parent.raw_text),
                )
            # Step 2.2 & 2.3：将该父组向下拆成精准子块，拼检索头 + 挂权限后生成 ChildChunk
            for c_type, page_no, page_end, bbox, c_text in self._split_parent_to_children(
                p_blocks, sec_path, meta.source_file
            ):
                sec_label = sec_path or "正文"
                # 检索头注入：算向量用 embedding_text（消除"该参数"类指代不明），
                # 前端高亮与核对用干净原文 raw_text，两者分开存放互不干扰
                embed_txt = f"[文档: {meta.source_file} | 章节: {sec_label}]\n{c_text}"
                child_key = f"{meta.doc_id}:c:{child_idx}:{page_no}"
                chunk_id = make_deterministic_uuid(child_key)
                # 向量库不支持 SQL JOIN，必须把 department/clearance_rank/workshop_scope
                # 直接冗余抄到每条子块上，供检索时单次完成二维 RBAC 预过滤
                child = ChildChunk(
                    chunk_id=chunk_id,
                    parent_id=parent_id,
                    doc_id=meta.doc_id,
                    source_file=meta.source_file,
                    chunk_index=child_idx,
                    section_path=sec_path,
                    block_type=c_type,  # type: ignore[arg-type]
                    page_no=page_no,
                    page_end=page_end,
                    bbox=bbox,
                    raw_text=c_text,
                    embedding_text=embed_txt,
                    token_count=count_tokens(embed_txt),
                    department=meta.department,
                    clearance_level=meta.clearance_level,
                    clearance_rank=meta.clearance_rank,
                    workshop_scope=meta.workshop_scope,
                )
                children.append(child)
                if debug:
                    logger.debug(
                        "    [Step 2.3] ChildChunk#%d | make_deterministic_uuid(%r) => %s | "
                        "parent_id=%s | type=%r | p.%d%s | bbox=%s | tokens=%d | "
                        "clearance=%s(rank=%d) | workshop=%s",
                        child_idx,
                        child_key,
                        chunk_id,
                        parent_id,
                        child.block_type,
                        child.page_no,
                        f"..p.{child.page_end}" if child.page_end else "",
                        short_bbox(child.bbox),
                        child.token_count,
                        child.clearance_level,
                        child.clearance_rank,
                        child.workshop_scope,
                    )
                    logger.debug("      raw_text      : %r", preview(child.raw_text))
                    logger.debug("      embedding_text: %r", preview(child.embedding_text))
                child_idx += 1

        result = ChunkingResult(doc_id=meta.doc_id, parents=parents, children=children)
        if debug:
            p_types = dict(Counter(p.block_type for p in parents))
            c_types = dict(Counter(c.block_type for c in children))
            c_toks = [c.token_count for c in children]
            cross_page = sum(1 for c in children if c.page_end is not None)
            over_budget = [c.chunk_index for c in children if c.token_count > self.child_max_tokens]
            logger.debug("=" * 88)
            logger.debug(
                "[Phase 2 完成] 输出 ChunkingResult | Parent=%d %s | Child=%d %s | "
                "跨页子块=%d | Child Token(min/avg/max)=%s | 超预算校验=%s",
                len(parents),
                p_types,
                len(children),
                c_types,
                cross_page,
                (
                    f"{min(c_toks)}/{round(sum(c_toks) / len(c_toks), 1)}/{max(c_toks)}"
                    if c_toks
                    else "N/A"
                ),
                (
                    f"全部 <= {self.child_max_tokens} ✅"
                    if not over_budget
                    else f"超预算 chunk_index={over_budget} ⚠️"
                ),
            )
        return result

    def _group_parents(
        self, blocks: list[CleanBlock]
    ) -> list[tuple[str, str, list[CleanBlock]]]:
        """向上聚大块：跳过 image，表格独立成父块，同章节正文/代码按预算聚合。"""
        debug = logger.isEnabledFor(logging.DEBUG)
        if debug:
            logger.debug(
                "  [Step 2.1] _group_parents() | 输入: %d 个 CleanBlock (parent_max_tokens=%d)",
                len(blocks),
                self.parent_max_tokens,
            )
        groups: list[tuple[str, str, list[CleanBlock]]] = []
        buf: list[CleanBlock] = []
        buf_sec = ""
        buf_tokens = 0

        def flush_buf(reason: str) -> None:
            """结算当前缓冲为 section_group；若里面只有光秃秃的标题而无正文，则直接丢弃。"""
            nonlocal buf_tokens
            if buf:
                if any(b.block_type != "title" for b in buf):
                    groups.append(("section_group", buf_sec, list(buf)))
                    if debug:
                        logger.debug(
                            "    [结算父组] 原因=[%s] => ParentGroup#%d(type='section_group', "
                            "sec=%r, blocks=%d, tokens=%d)",
                            reason,
                            len(groups) - 1,
                            buf_sec,
                            len(buf),
                            buf_tokens,
                        )
                elif debug:
                    # 典型场景：小节标题紧接着就是一张独立表格（如"1.2参数定义"下面直接是表）
                    logger.debug(
                        "    [丢弃纯标题缓冲] 原因=[%s] | 仅含 %d 个 title 块, sec=%r",
                        reason,
                        len(buf),
                        buf_sec,
                    )
            buf.clear()
            buf_tokens = 0

        for b_idx, blk in enumerate(blocks):
            if blk.block_type == "image" or not blk.content.strip():
                # 图片块留给 Day 23 视觉大模型（VLM）读图后再回填文本；空块直接忽略
                if debug:
                    skip_why = "image块留给Day23 VLM" if blk.block_type == "image" else "空内容"
                    logger.debug(
                        "    block#%d p.%d type=%r -> 跳过 (%s)",
                        b_idx,
                        blk.page_no,
                        blk.block_type,
                        skip_why,
                    )
                continue
            if blk.block_type == "table":
                # 表格独立成父块：先结算前面累积的正文，不把表格混进正文父组防止语义混淆
                flush_buf("遇到独立表格")
                groups.append(("table", blk.section_path, [blk]))
                if debug:
                    logger.debug(
                        "    block#%d p.%d%s type='table' (%d tok) -> 独立成父组 ParentGroup#%d "
                        "(sec=%r)",
                        b_idx,
                        blk.page_no,
                        f"..p.{blk.page_end}" if blk.page_end else "",
                        count_tokens(blk.content),
                        len(groups) - 1,
                        blk.section_path,
                    )
                continue
            tok = count_tokens(blk.content)
            # 触发父组结算的两种条件：换章节了，或者加上当前块会超过 parent_max_tokens
            if buf:
                triggers: list[str] = []
                if blk.section_path != buf_sec:
                    triggers.append(f"章节切换 {buf_sec!r} -> {blk.section_path!r}")
                if buf_tokens + tok > self.parent_max_tokens:
                    triggers.append(
                        f"超父块预算 {buf_tokens}+{tok}={buf_tokens + tok}>{self.parent_max_tokens}"
                    )
                if triggers:
                    flush_buf(" & ".join(triggers))
            buf_sec = blk.section_path
            buf.append(blk)
            buf_tokens += tok
            if debug:
                logger.debug(
                    "    block#%d p.%d type=%r (%d tok) -> 收入缓冲 (sec=%r, buf=%d块 %d/%d tok)",
                    b_idx,
                    blk.page_no,
                    blk.block_type,
                    tok,
                    buf_sec,
                    len(buf),
                    buf_tokens,
                    self.parent_max_tokens,
                )
        flush_buf("文档结束")
        if debug:
            logger.debug("  [Step 2.1 完成] 共聚出 %d 个父组", len(groups))
        return groups

    def _split_parent_to_children(
        self, p_blocks: list[CleanBlock], sec_path: str, source_file: str
    ) -> list[tuple[str, int, int | None, list[float], str]]:
        """向下切子块：扣除检索头预算，合并同页单页正文，跨页块透传 page_end。"""
        debug = logger.isEnabledFor(logging.DEBUG)
        prefix_str = f"[文档: {source_file} | 章节: {sec_path or '正文'}]\n"
        prefix_tok = count_tokens(prefix_str)
        # 提前扣除检索头本身占的 token 和 4 个安全余量（min 64），确保最终 embedding_text 不超限
        eff_max = max(64, self.child_max_tokens - prefix_tok - 4)
        if debug:
            logger.debug(
                "    [_split_parent_to_children] 检索头=%r (%d tok) | "
                "eff_max = max(64, %d - %d - 4) = %d tok | 输入 p_blocks=%d 个",
                preview(prefix_str, 80),
                prefix_tok,
                self.child_max_tokens,
                prefix_tok,
                eff_max,
                len(p_blocks),
            )
        out: list[tuple[str, int, int | None, list[float], str]] = []

        # 阶段 A：把同页且非跨页缝合的连续 text 块先合并成 run（减少碎块并合并 bbox）
        merged_runs: list[tuple[str, int, int | None, list[float], list[str]]] = []
        for idx, blk in enumerate(p_blocks):
            if blk.block_type == "title":
                # 标题内容已经放进检索头 [文档 | 章节] 里了，子块正文不再重复放标题
                if debug:
                    logger.debug("      p_block#%d type='title' -> 跳过（标题已写入检索头）", idx)
                continue
            if blk.block_type in ("table", "code"):
                # 表格与代码块各自独立成 run，绝不与前后正文粘在一起切分
                merged_runs.append(
                    (blk.block_type, blk.page_no, blk.page_end, list(blk.bbox), [blk.content])
                )
                if debug:
                    logger.debug(
                        "      p_block#%d type=%r p.%d%s -> 独立 run#%d",
                        idx,
                        blk.block_type,
                        blk.page_no,
                        f"..p.{blk.page_end}" if blk.page_end else "",
                        len(merged_runs) - 1,
                    )
            elif (
                merged_runs
                and merged_runs[-1][0] == "text"
                and merged_runs[-1][1] == blk.page_no
                and merged_runs[-1][2] is None
                and blk.page_end is None
            ):
                # 仅合并同页且非跨页缝合的连续正文，既减少碎片又不抹掉跨页页码边界
                prev_type, prev_pg, prev_end, prev_box, texts = merged_runs[-1]
                texts.append(blk.content)
                new_box = _merge_bbox(prev_box, blk.bbox)
                merged_runs[-1] = (prev_type, prev_pg, prev_end, new_box, texts)
                if debug:
                    logger.debug(
                        "      p_block#%d type='text' p.%d -> 并入同页单页 run#%d (现含 %d 段)",
                        idx,
                        blk.page_no,
                        len(merged_runs) - 1,
                        len(texts),
                    )
            else:
                merged_runs.append(
                    ("text", blk.page_no, blk.page_end, list(blk.bbox), [blk.content])
                )
                if debug:
                    why = "跨页缝合块" if blk.page_end is not None else "新页/首个正文"
                    logger.debug(
                        "      p_block#%d type='text' p.%d%s -> 新建 run#%d (%s)",
                        idx,
                        blk.page_no,
                        f"..p.{blk.page_end}" if blk.page_end else "",
                        len(merged_runs) - 1,
                        why,
                    )

        # 阶段 B：按 run 类型路由到对应的切分策略（表格复刻表头 / 代码零重叠 / 正文带重叠）
        for r_idx, (r_type, page_no, page_end, bbox, texts) in enumerate(merged_runs):
            joined = "\n\n".join(texts).strip()
            if not joined:
                continue
            if debug:
                logger.debug(
                    "      [分发 run#%d] type=%r p.%d%s | 合并段数=%d | %d tok | bbox=%s",
                    r_idx,
                    r_type,
                    page_no,
                    f"..p.{page_end}" if page_end else "",
                    len(texts),
                    count_tokens(joined),
                    short_bbox(bbox),
                )
            if r_type == "table":
                for piece in split_table_with_header(joined, max_tokens=eff_max):
                    out.append(("table", page_no, page_end, bbox, piece))
            elif r_type == "code":
                # 代码片段重叠容易破坏语法块/JSON 结构，故 overlap_tokens 固定为 0
                for piece in recursive_split_text(joined, max_tokens=eff_max, overlap_tokens=0):
                    out.append(("code", page_no, page_end, bbox, piece))
            else:
                for piece in recursive_split_text(
                    joined, max_tokens=eff_max, overlap_tokens=self.child_overlap_tokens
                ):
                    out.append(("text", page_no, page_end, bbox, piece))
        if debug:
            logger.debug("    [_split_parent_to_children 完成] 输出 %d 个子块草稿", len(out))
        return out
