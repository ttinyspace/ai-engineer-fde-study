"""Day 18 两阶段漏斗精排模块：统一异步 Rerank 适配器、预处理限坑、Sigmoid 归一化与优雅降级。

基于本机实测核验的真实 `/v1/rerank` 响应契约（2026-12-22）：
1. `qwen3-reranker-8b`（AIHubMix / 兼容 OpenAI 风格）:
   `{"results": [{"document": "...", "relevance_score": 0.9841, "index": 0}], "usage": {...}}`
2. `cohere-rerank-v4.0-fast`:
   `{"results": [{"index": 0, "relevance_score": 0.7811}], "meta": {"billed_units": ...}}`
3. `jina-reranker-v3`:
   `{"results": [{"index": 0, "relevance_score": 0.458}, {"index": 1, "relevance_score": -0.092}]}`
   ⚠️ 注意：`jina-reranker-v3` 返回的 `relevance_score` **可能为负数**，严禁强加 `ge=0.0`！
4. 阿里云 DashScope 原生接口（如 `gte-rerank-v2`）:
   请求体嵌套 `input` / `parameters`，响应体嵌套 `output.results`。

工程防线：
- 进精排前拼回 `[文件名 | 章节路径]` 上下文前缀防孤立切片误杀，并限制单 `parent_id` 最多占 2 坑；
- 精排属提质增强层，强制短超时保护，任何超时/5xx/解析异常均打告警并优雅降级回退粗排 Top-K；
- 严格区分不同模型的分数区间，支持按需启用数值稳定 `sigmoid()`，绝不跨模型硬复用拒答阈值。
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from solar_cz_ai.rag.bm25_retriever import SolarTokenizer
from solar_cz_ai.rag.query_rewriter import (
    SubQueryHitGroup,
    extract_industrial_codes,
)
from solar_cz_ai.rag.vector_store import RetrievedChild

logger = logging.getLogger(__name__)


def sigmoid(logit: float) -> float:
    """数值稳定的 Sigmoid 挤压函数：将任意实数 Logit (-∞, +∞) 映射至 (0, 1)。

    分正负两支计算，避免 `logit=-1000` 时直接算 `math.exp(-logit)` 触发 OverflowError。
    """
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


def format_rerank_document(child: RetrievedChild, *, max_chars: int = 1800) -> str:
    """构造送入精排模型的文本：补回 `[文件名 | 章节路径]` 上下文头并做长度封顶保护。"""
    header = (
        f"[{child.source_file} | {child.section_path}]"
        if child.section_path.strip()
        else f"[{child.source_file}]"
    )
    full_text = f"{header}\n{child.raw_text.strip()}"
    if max_chars > 0 and len(full_text) > max_chars:
        return full_text[:max_chars]
    return full_text


def limit_candidates_per_parent(
    candidates: Sequence[RetrievedChild],
    *,
    max_per_parent: int = 2,
    max_total: int = 30,
) -> list[RetrievedChild]:
    """进精排前保序去重并限制同一父块最大占位，防止一张长表拆出 10 个子块霸占全部坑位。"""
    if max_per_parent <= 0:
        raise ValueError("max_per_parent 必须大于 0")
    if max_total <= 0:
        raise ValueError("max_total 必须大于 0")

    seen_chunks: set[str] = set()
    parent_counts: Counter[str] = Counter()
    kept: list[RetrievedChild] = []

    for item in candidates:
        if item.chunk_id in seen_chunks:
            continue
        if parent_counts[item.parent_id] >= max_per_parent:
            continue
        seen_chunks.add(item.chunk_id)
        parent_counts[item.parent_id] += 1
        kept.append(item)
        if len(kept) >= max_total:
            break

    return kept


class RerankScoreItem(BaseModel):
    """精排服务返回的单条打分项。

    注意：`relevance_score` 刻意不限制 `ge=0.0`，因为 `bge-reranker` 原始 Logit
    以及实测 `jina-reranker-v3` 均可能返回负数！
    """

    index: int = Field(ge=0)
    relevance_score: float


class RerankedChild(BaseModel):
    """精排重排后的单条候选，同时保留粗排/精排原始分与最终分方便评测和排障。"""

    child: RetrievedChild
    coarse_rank: int = Field(ge=1)
    coarse_score: float
    raw_rerank_score: float
    rerank_score: float


class RerankOutcome(BaseModel):
    """精排流水线统一返回对象。"""

    items: list[RerankedChild]
    used_fallback: bool = False
    fallback_reason: str | None = None
    filtered_out_count: int = Field(default=0, ge=0)
    all_below_threshold: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    model_name: str = ""


class RerankClient(Protocol):
    """统一精排客户端协议：屏蔽云 API、vLLM/TEI 与离线测试打桩差异。"""

    model_name: str

    async def score(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[RerankScoreItem]: ...


def _parse_rerank_results(
    raw_results: Any,
    *,
    doc_count: int,
) -> list[RerankScoreItem]:
    """统一解析不同供应商返回的结果数组，仅依赖核心字段 `index` 与 `relevance_score`。"""
    if not isinstance(raw_results, list):
        raise ValueError(f"精排响应 results 字段不是列表: {type(raw_results).__name__}")

    items: list[RerankScoreItem] = []
    seen_indices: set[int] = set()
    for row in raw_results:
        if not isinstance(row, dict):
            raise ValueError(f"精排结果项格式非法: {row!r}")
        if "index" not in row or "relevance_score" not in row:
            raise ValueError(f"精排结果项缺少 index 或 relevance_score: {row!r}")
        idx = int(row["index"])
        if idx < 0 or idx >= doc_count:
            raise ValueError(f"精排返回越界 index={idx}（文档总数={doc_count}）")
        if idx in seen_indices:
            continue
        seen_indices.add(idx)
        score = float(row["relevance_score"])
        if not math.isfinite(score):
            raise ValueError(f"精排返回非有限数值 relevance_score={score!r}")
        items.append(RerankScoreItem(index=idx, relevance_score=score))

    items.sort(key=lambda x: (-x.relevance_score, x.index))
    return items


class OpenAICompatibleReranker:
    """生产级异步 HTTP 精排适配器。

    同时兼容两种主流契约：
    - `standard`：AIHubMix `/v1/rerank`、SiliconFlow `/v1/rerank`、Jina `/v1/rerank`、
      Cohere `/v2/rerank`、vLLM `/v1/rerank`、DashScope 兼容端点 `/compatible-api/v1/reranks`；
    - `dashscope_native`：阿里云百炼原生 `gte-rerank-v2`（嵌套 `input` / `parameters` / `output`）。
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = "qwen3-reranker-8b",
        endpoint_path: str = "/rerank",
        api_style: Literal["standard", "dashscope_native"] = "standard",
        timeout_seconds: float = 3.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.model_name = model
        self._endpoint_path = "/" + endpoint_path.lstrip("/")
        self._api_style = api_style
        self._timeout_seconds = timeout_seconds
        self._external_client = http_client is not None
        self._http = http_client or httpx.AsyncClient(timeout=timeout_seconds)

    async def aclose(self) -> None:
        """仅关闭内部自建的连接池，绝不误关外部注入的共享 httpx.AsyncClient。"""
        if not self._external_client:
            await self._http.aclose()

    async def __aenter__(self) -> OpenAICompatibleReranker:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    async def score(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[RerankScoreItem]:
        if not documents:
            return []

        url = f"{self._base_url}{self._endpoint_path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        eff_top_n = min(top_n, len(documents)) if top_n is not None else len(documents)
        eff_timeout = timeout_seconds if timeout_seconds is not None else self._timeout_seconds

        if self._api_style == "dashscope_native":
            payload: dict[str, Any] = {
                "model": self.model_name,
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "top_n": eff_top_n,
                    "return_documents": False,
                },
            }
        else:
            payload = {
                "model": self.model_name,
                "query": query,
                "documents": documents,
                "top_n": eff_top_n,
            }

        resp = await self._http.post(
            url,
            headers=headers,
            json=payload,
            timeout=eff_timeout,
        )
        resp.raise_for_status()
        body = resp.json()

        raw_results = (
            body.get("output", {}).get("results")
            if self._api_style == "dashscope_native"
            else body.get("results")
        )
        return _parse_rerank_results(raw_results, doc_count=len(documents))


# 离线交叉打分器的领域同义短语对齐表（模拟真实 Cross-Encoder 的词级语义交叉匹配能力）
_CROSS_PHRASE_PAIRS: tuple[tuple[tuple[str, ...], tuple[str, ...], float], ...] = (
    (("三相不均", "三相异常"), ("三相电流不平衡", "不平衡"), 2.4),
    (("棱线没了", "棱线突然没了", "棱没了"), ("晶棱消失", "位错", "断线"), 2.6),
    (("开盖", "掀盖"), ("开启主室炉门", "炉门", "冷却降至"), 2.2),
    (("容器", "用满", "快用满"), ("石英坩埚", "额定使用寿命", "炉次"), 2.2),
    (("装料量", "投料"), ("装料能力", "投料量区间"), 1.6),
    (("怎么处理", "怎么查", "故障原因"), ("排查", "需", "应立即", "请校准"), 0.4),
)

# 仅用于辨别“用户指明了某个同前缀编号（如 ALM-412），候选却是另一个编号（ALM-413）”的惩罚
_EXACT_CODE_PREFIX_RE = __import__("re").compile(r"^([A-Za-z]+)-")


class LexicalCrossReranker:
    """离线确定性交叉打分器（仅供零网费单测与 Day 18 教学离线对比，非生产神经网络模型）。

    输出为未封顶的原始 Logit 区间实数（约 -4.0 ~ +6.0），可配合 `apply_sigmoid=True`
    真实演练 Logit -> Sigmoid 归一化与阈值拦截链路。
    """

    def __init__(self, tokenizer: SolarTokenizer | None = None) -> None:
        self.model_name = "offline:LexicalCrossReranker"
        self._tokenizer = tokenizer or SolarTokenizer()

    def _score_one(self, query: str, document: str) -> float:
        q_lower = query.lower()
        d_lower = document.lower()
        q_codes = [c.lower() for c in extract_industrial_codes(query)]
        d_codes = [c.lower() for c in extract_industrial_codes(document)]
        d_code_set = set(d_codes)

        logit = -1.8

        # 1. 工业编号交叉核对：精确命中大幅加分；同前缀错编号（如问 ALM-412 却遇到 ALM-413）重罚
        for qc in q_codes:
            if qc in d_code_set:
                logit += 3.2
            else:
                m_prefix = _EXACT_CODE_PREFIX_RE.match(qc)
                if m_prefix:
                    prefix = m_prefix.group(1) + "-"
                    if any(dc.startswith(prefix) for dc in d_code_set):
                        logit -= 2.0

        # 2. 跨表述短语交叉匹配（模拟 Cross-Encoder 注意力锁死“三相不均 ↔ 三相电流不平衡”）
        for q_hints, d_hints, bonus in _CROSS_PHRASE_PAIRS:
            if any(h in q_lower for h in q_hints) and any(h in d_lower for h in d_hints):
                logit += bonus

        # 3. 词元覆盖率与字面命中加权
        q_tokens = self._tokenizer.tokenize(query, for_search=False)
        d_tokens = set(self._tokenizer.tokenize(document, for_search=True))
        if q_tokens:
            matched = sum(1 for tok in q_tokens if tok in d_tokens)
            logit += 2.2 * (matched / len(q_tokens))

        return round(logit, 6)

    async def score(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[RerankScoreItem]:
        del timeout_seconds
        scored = [
            RerankScoreItem(index=idx, relevance_score=self._score_one(query, doc))
            for idx, doc in enumerate(documents)
        ]
        scored.sort(key=lambda x: (-x.relevance_score, x.index))
        return scored[:top_n] if top_n is not None else scored


class RerankPipeline:
    """两阶段漏斗精排编排器：限坑预处理 -> 超时保护打分 -> 可选 Sigmoid -> 阈值过滤 -> 优雅降级。"""

    def __init__(
        self,
        *,
        client: RerankClient,
        apply_sigmoid: bool = False,
        timeout_seconds: float = 2.5,
        max_per_parent: int = 2,
        max_candidates: int = 30,
        max_doc_chars: int = 1800,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        self._client = client
        self._apply_sigmoid = apply_sigmoid
        self._timeout_seconds = timeout_seconds
        self._max_per_parent = max_per_parent
        self._max_candidates = max_candidates
        self._max_doc_chars = max_doc_chars

    def _build_fallback_outcome(
        self,
        candidates: Sequence[RetrievedChild],
        *,
        top_k: int,
        reason: str,
        latency_ms: float,
    ) -> RerankOutcome:
        fallback_items = [
            RerankedChild(
                child=child,
                coarse_rank=rank,
                coarse_score=child.score,
                raw_rerank_score=child.score,
                rerank_score=child.score,
            )
            for rank, child in enumerate(candidates[:top_k], start=1)
        ]
        return RerankOutcome(
            items=fallback_items,
            used_fallback=True,
            fallback_reason=reason,
            filtered_out_count=0,
            all_below_threshold=False,
            latency_ms=latency_ms,
            model_name=self._client.model_name,
        )

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChild],
        *,
        top_k: int = 5,
        min_score_threshold: float | None = None,
        timeout_seconds: float | None = None,
    ) -> RerankOutcome:
        """执行单基准问题的精排重排，超时或异常时无缝回退粗排 Top-K。"""
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if not candidates:
            return RerankOutcome(items=[], model_name=self._client.model_name)

        prepared = limit_candidates_per_parent(
            candidates,
            max_per_parent=self._max_per_parent,
            max_total=self._max_candidates,
        )
        documents = [
            format_rerank_document(child, max_chars=self._max_doc_chars)
            for child in prepared
        ]
        eff_timeout = timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        start = time.perf_counter()

        try:
            score_items = await asyncio.wait_for(
                self._client.score(
                    query,
                    documents,
                    top_n=len(documents),
                    timeout_seconds=eff_timeout,
                ),
                timeout=eff_timeout,
            )
        except Exception as exc:
            # 注意：不捕获 BaseException，确保 asyncio.CancelledError 正常向上传播
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "精排模型 %s 失败或超时（%.1fms），优雅降级回退粗排 Top-%d: %s",
                self._client.model_name,
                elapsed_ms,
                top_k,
                reason,
            )
            return self._build_fallback_outcome(
                prepared,
                top_k=top_k,
                reason=reason,
                latency_ms=elapsed_ms,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        scored_rows: list[RerankedChild] = []
        for s_item in score_items:
            coarse_child = prepared[s_item.index]
            norm_score = (
                sigmoid(s_item.relevance_score)
                if self._apply_sigmoid
                else s_item.relevance_score
            )
            scored_rows.append(
                RerankedChild(
                    child=coarse_child.model_copy(update={"score": norm_score}),
                    coarse_rank=s_item.index + 1,
                    coarse_score=coarse_child.score,
                    raw_rerank_score=s_item.relevance_score,
                    rerank_score=norm_score,
                )
            )

        # 确定性排序：精排分降序 -> 粗排原名次升序 -> chunk_id 字典序
        scored_rows.sort(
            key=lambda r: (-r.rerank_score, r.coarse_rank, r.child.chunk_id)
        )
        top_rows = scored_rows[:top_k]

        filtered_out = 0
        if min_score_threshold is not None:
            kept_rows = [r for r in top_rows if r.rerank_score >= min_score_threshold]
            filtered_out = len(top_rows) - len(kept_rows)
            all_below = len(kept_rows) == 0
            top_rows = kept_rows
        else:
            all_below = False

        return RerankOutcome(
            items=top_rows,
            used_fallback=False,
            filtered_out_count=filtered_out,
            all_below_threshold=all_below,
            latency_ms=elapsed_ms,
            model_name=self._client.model_name,
        )

    async def rerank_multi_intent(
        self,
        groups: Sequence[SubQueryHitGroup],
        *,
        top_k: int = 6,
        min_score_threshold: float | None = None,
        timeout_seconds: float | None = None,
    ) -> RerankOutcome:
        """多意图精排：让每个子问用自己的子问文本精排自己的配额池，再轮询去重合并。

        避免拿“查 B002 工单”去给“拉晶断线 SOP”打低分误杀！
        """
        non_empty = [g for g in groups if g.hits]
        if not non_empty:
            return RerankOutcome(items=[], model_name=self._client.model_name)

        per_group_k = max(1, math.ceil(top_k / len(non_empty)))
        outcomes = list(
            await asyncio.gather(
                *(
                    self.rerank(
                        g.sub_query,
                        g.hits,
                        top_k=per_group_k,
                        min_score_threshold=min_score_threshold,
                        timeout_seconds=timeout_seconds,
                    )
                    for g in non_empty
                )
            )
        )

        # 按轮询顺序去重合并各子问精排后的 Top 结果，确保每个意图都有代表进入最终上下文
        seen_ids: set[str] = set()
        merged: list[RerankedChild] = []
        cursors = [0] * len(outcomes)
        while len(merged) < top_k:
            progressed = False
            for idx, outcome in enumerate(outcomes):
                while cursors[idx] < len(outcome.items):
                    row = outcome.items[cursors[idx]]
                    cursors[idx] += 1
                    if row.child.chunk_id in seen_ids:
                        continue
                    seen_ids.add(row.child.chunk_id)
                    merged.append(row)
                    progressed = True
                    break
                if len(merged) >= top_k:
                    break
            if not progressed:
                break

        used_fallback = any(o.used_fallback for o in outcomes)
        reasons = [o.fallback_reason for o in outcomes if o.fallback_reason]
        return RerankOutcome(
            items=merged,
            used_fallback=used_fallback,
            fallback_reason="; ".join(reasons) if reasons else None,
            filtered_out_count=sum(o.filtered_out_count for o in outcomes),
            all_below_threshold=len(merged) == 0,
            latency_ms=max((o.latency_ms for o in outcomes), default=0.0),
            model_name=self._client.model_name,
        )
