"""面向工业专有名词/编号保护的中文分词器与 BM25 稀疏检索索引。

核心工程设计：
1. 工业编号保护（正则优先提取 `ALM-304`、`SC-108`、`JSG-1600`、`WO-20261217-089`、`B002` 等），
   防止 jieba 默认把连字符编号拆成无意义碎片；
2. 领域词典只在初始化阶段注入一次，避免高并发热路径重复加载；
3. 按 `doc_id` 分组维护并支持原子删旧重建，彻底消灭文档改短后残留的幽灵切片；
4. 严格执行 `score > 0`、真实词面交集与 `MetadataFilter` 权限过滤三重防线；
5. 通过 `asyncio.to_thread` 卸载 CPU 密集的分词与打分计算，防阻塞 FastAPI 事件循环。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable

import jieba
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from solar_cz_ai.rag.vector_store import RetrievedChild
from solar_cz_ai.schemas.rag_chunk import ChildChunk

# 光伏拉晶领域高频复合词：防止 jieba 默认把“单晶炉”拆成“单晶”+“炉”
DEFAULT_DOMAIN_WORDS: tuple[str, ...] = (
    "单晶炉",
    "石英坩埚",
    "热场",
    "拉速",
    "液面晃动",
    "断线",
    "位错",
    "复投",
    "等径",
    "收尾",
    "引晶",
    "放肩",
    "晶盛",
    "晶盛机电",
    "松瓷",
    "松瓷机电",
    "真空泄漏",
    "氩气吹扫",
    "加热器",
    "副室",
    "主室",
    "热偶",
    "少子寿命",
    "成晶率",
    "电阻率",
    "掉棒",
    "漏硅",
    "功率漂移",
)

# 仅剔除纯问句助词与高频虚词，绝不误删“停炉”“降速”“吹扫”等关键业务动词
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "的",
        "了",
        "不",
        "吗",
        "呢",
        "啊",
        "吧",
        "和",
        "与",
        "及",
        "或",
        "在",
        "对",
        "把",
        "被",
        "从",
        "到",
        "向",
        "是",
        "有",
        "什么",
        "怎么",
        "如何",
        "请问",
        "是什么",
        "怎么办",
        "一下",
        "这个",
        "那个",
        "哪些",
        "为什么",
        "处理",
        "方法",
        "应该",
        "需要",
        "可以",
    }
)

# 优先级：多段连字符编号(WO-20261217-089 / ALM-304 / JSG-1600 / WS-01)
#       -> 字母+数字短码(B002 / C003) -> 3~6位纯数字码(117 / 116 / 1600)
_CODE_TOKEN_RE = re.compile(
    r"[A-Za-z]{1,8}(?:-[A-Za-z0-9]+)+|[A-Za-z]{1,4}\d{2,6}|\d{3,6}"
)
# 过滤仅含标点/空白的碎片
_VALID_TOKEN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


class MetadataFilter(BaseModel):
    """BM25 侧与 Qdrant 侧严格对齐的元数据与二维权限前置过滤条件。"""

    doc_ids: list[str] | None = None
    max_clearance_rank: int | None = Field(default=None, ge=1, le=4)
    allowed_workshops: list[str] | None = None

    def matches(self, child: ChildChunk) -> bool:
        """判断单个子块是否满足过滤条件，确保绝不越权召回。"""
        if self.doc_ids is not None and child.doc_id not in self.doc_ids:
            return False
        if self.max_clearance_rank is not None and child.clearance_rank > self.max_clearance_rank:
            return False
        if self.allowed_workshops is not None and (
            child.workshop_scope != "ALL" and child.workshop_scope not in self.allowed_workshops
        ):
            return False
        return True


class SolarTokenizer:
    """结合工业编号正则保护与 jieba 领域词典的轻量分词器。"""

    def __init__(
        self,
        *,
        domain_words: Iterable[str] = DEFAULT_DOMAIN_WORDS,
        stopwords: Iterable[str] = DEFAULT_STOPWORDS,
    ) -> None:
        self._tokenizer = jieba.Tokenizer()
        # 初始化阶段一次性加载词典，避免每次请求重复加载带来的 CPU 抖动
        self._tokenizer.initialize()
        for word in domain_words:
            w = word.strip()
            if w:
                self._tokenizer.add_word(w, freq=10000)
        self._stopwords = {w.strip().lower() for w in stopwords if w.strip()}

    def tokenize(self, text: str, *, for_search: bool = False) -> list[str]:
        """将文本切分为小写检索词元序列。

        - 建库时建议 `for_search=True`（调用 `cut_for_search`，增加细粒度子词提高召回）
        - 查询时建议 `for_search=False`（调用 `cut`，保持查询意图紧凑减少误召回）
        """
        cleaned = text.strip()
        if not cleaned:
            return []

        tokens: list[str] = []
        cursor = 0
        # 先按工业编号切出“保护区”，仅把编号之间的普通文本交给 jieba 处理
        for match in _CODE_TOKEN_RE.finditer(cleaned):
            start, end = match.span()
            if start > cursor:
                tokens.extend(self._cut_segment(cleaned[cursor:start], for_search=for_search))
            code_tok = match.group(0).lower()
            tokens.append(code_tok)
            cursor = end

        if cursor < len(cleaned):
            tokens.extend(self._cut_segment(cleaned[cursor:], for_search=for_search))

        return tokens

    def _cut_segment(self, segment: str, *, for_search: bool) -> list[str]:
        raw_iter = (
            self._tokenizer.cut_for_search(segment)
            if for_search
            else self._tokenizer.cut(segment)
        )
        out: list[str] = []
        for raw in raw_iter:
            tok = raw.strip().lower()
            if not tok or not _VALID_TOKEN_RE.search(tok):
                continue
            if tok in self._stopwords:
                continue
            out.append(tok)
        return out


class BM25Index:
    """按 doc_id 托管的子块 BM25 稀疏检索索引（支持增量替换与权限过滤）。"""

    def __init__(
        self,
        *,
        tokenizer: SolarTokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self._tokenizer = tokenizer or SolarTokenizer()
        self._k1 = k1
        self._b = b
        self._epsilon = epsilon

        # 以 doc_id 为键分组存放子块，保证文档更新/删除时能整篇替换、零幽灵残留
        self._docs: dict[str, list[ChildChunk]] = {}
        self._flat_children: list[ChildChunk] = []
        self._flat_token_sets: list[frozenset[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._flat_children)

    def _rebuild(self) -> None:
        flat_children: list[ChildChunk] = []
        corpus: list[list[str]] = []
        token_sets: list[frozenset[str]] = []

        for children in self._docs.values():
            for child in children:
                # 建库使用带 [文档 | 章节] 检索头的 embedding_text，提升标题编号命中率
                toks = self._tokenizer.tokenize(child.embedding_text, for_search=True)
                flat_children.append(child)
                corpus.append(toks)
                token_sets.append(frozenset(toks))

        self._flat_children = flat_children
        self._flat_token_sets = token_sets
        self._bm25 = (
            BM25Okapi(corpus, k1=self._k1, b=self._b, epsilon=self._epsilon)
            if corpus
            else None
        )

    def upsert_children(self, doc_id: str, children: list[ChildChunk]) -> None:
        """按 doc_id 整篇替换子块并重建 BM25 统计量（文档改短不会残留旧切片）。"""
        if not children:
            self._docs.pop(doc_id, None)
        else:
            self._docs[doc_id] = list(children)
        self._rebuild()

    def delete_by_doc_id(self, doc_id: str) -> None:
        """按 doc_id 删除整篇文档子块并重建索引。"""
        if doc_id in self._docs:
            self._docs.pop(doc_id)
            self._rebuild()

    def add_children(self, children: list[ChildChunk]) -> None:
        """批量导入多篇文档子块（按 doc_id 自动归组替换，仅重建一次索引）。"""
        grouped: dict[str, list[ChildChunk]] = {}
        for child in children:
            grouped.setdefault(child.doc_id, []).append(child)
        for doc_id, items in grouped.items():
            self._docs[doc_id] = items
        self._rebuild()

    def search_sync(
        self,
        query: str,
        *,
        top_k: int = 10,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChild]:
        """同步执行 BM25 检索，返回按 (score 降序, chunk_id 升序) 稳定排序的切片。"""
        if top_k <= 0 or self._bm25 is None:
            return []

        query_tokens = self._tokenizer.tokenize(query, for_search=False)
        if not query_tokens:
            return []
        query_token_set = frozenset(query_tokens)

        scores = self._bm25.get_scores(query_tokens)
        candidates: list[tuple[float, ChildChunk]] = []
        for idx, child in enumerate(self._flat_children):
            # 防线 1：先校验权限/元数据过滤，绝不越权返回
            if metadata_filter is not None and not metadata_filter.matches(child):
                continue
            # 防线 2：必须存在真实词面交集（挡住边缘噪声）
            if not (query_token_set & self._flat_token_sets[idx]):
                continue
            score = float(scores[idx])
            # 防线 3：仅保留严格大于 0 的得分（小语料下 df==N/2 会出现 0.0）
            if score <= 0.0:
                continue
            candidates.append((score, child))

        candidates.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            RetrievedChild(
                chunk_id=child.chunk_id,
                parent_id=child.parent_id,
                doc_id=child.doc_id,
                source_file=child.source_file,
                section_path=child.section_path,
                block_type=child.block_type,
                page_no=child.page_no,
                page_end=child.page_end,
                bbox=list(child.bbox),
                raw_text=child.raw_text,
                score=score,
                department=child.department,
                clearance_level=child.clearance_level,
                clearance_rank=child.clearance_rank,
                workshop_scope=child.workshop_scope,
            )
            for score, child in candidates[:top_k]
        ]

    async def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChild]:
        """异步检索封装：将 CPU 密集的 jieba 分词与 BM25 打分卸载到工作线程。"""
        return await asyncio.to_thread(
            self.search_sync,
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )
