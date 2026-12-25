"""Day 18 查询前端模块：前置短路门控、指代消解、多意图拆解与并发多路召回合并。

核心工程设计（严格对齐 Day 18-01 讲义）：
1. 短路门控：单轮无指代、无多意图连接词、无极端口语的明确问题直接跳过 LLM，
   将 60%+ 简单请求的改写耗时压为 0 ms、成本压为 $0；
2. 工业编号零丢失校验：正则提取 `ALM-304`、`SC-108`、`JSG-1600`、`WO-20261217-089`、`B002` 等编号，
   若改写模型误吞或篡改，后处理自动补回并标记 `missing_codes_repaired=True`；
3. 话题切换防污染：Prompt 明确要求在检测到新话题时置 `is_topic_switched=True` 且不得硬拼上一轮实体；
4. 结构化输出 + 降级：优先走 `client.chat.completions.parse()`（strict JSON Schema），
   遇 `BadRequestError` 自动回退 `json_object` + Schema 提示 + Pydantic 校验；
5. 短超时优雅回退：任意超时或异常（不吞 `asyncio.CancelledError`）打日志并回退原句检索；
6. 双模式合并护栏：
   - 同义改写扩展（`synonym_expand`）：复用 Day 17 的 `reciprocal_rank_fusion` 跨查询融合；
   - 多意图拆解（`multi_intent`）：严禁直接混做全局 RRF，
     改用 `merge_quota_allocation` 按子问保底留配额！
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

import openai
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models

from solar_cz_ai.rag.bm25_retriever import MetadataFilter
from solar_cz_ai.rag.hybrid_retriever import (
    HybridRetriever,
    reciprocal_rank_fusion,
    to_retrieved_children,
)
from solar_cz_ai.rag.vector_store import RetrievedChild

logger = logging.getLogger(__name__)

# 工业编号正则：优先匹配多段连字符编码（WO-20261217-089 / ALM-304 / JSG-1600 / WS-01），
# 其次匹配炉台/设备短码（B002 / C003），避免把普通炉温或天数数字误判为设备编号
_INDUSTRIAL_CODE_RE = re.compile(r"[A-Za-z]{1,8}(?:-[A-Za-z0-9]+)+|[A-Za-z]{1,4}\d{2,6}")

# 指代省略线索：一旦出现则绝不能短路，必须结合历史消解指代
_COREFERENCE_HINTS: tuple[str, ...] = (
    "它",
    "这台",
    "那台",
    "这个炉",
    "那个炉",
    "上面",
    "刚才",
    "那个报警",
    "这个报警",
    "同上",
    "继续",
    "再说说",
    "那它",
    "换成它",
    "它的",
)

# 多意图连接词：一旦出现则交由 LLM 判断是否需要拆解成多条独立子查询
_MULTI_INTENT_HINTS: tuple[str, ...] = (
    "顺便",
    "另外",
    "同时",
    "还有",
    "以及",
    "顺带",
    "并且",
    "外加",
    "顺手",
)

# 明显极端口语表述：术语跨度大，交由 LLM 做同义扩展提高召回
_COLLOQUIAL_HINTS: tuple[str, ...] = (
    "锅快到寿",
    "掀盖",
    "棱没了",
    "棱线没了",
    "棱线突然没了",
    "用满规定次数",
    "快用满",
)

QUERY_REWRITE_SYSTEM_PROMPT = """你是 Solar-CZ AI Hub 光伏拉晶知识库的查询改写前置模块。
请根据最近几轮精简对话历史与当前用户提问，严格按以下 4 条规则输出 JSON：
1. 【指代消解】若当前提问确实承接上文且含“它/这台/那个/上面”等指代或省略，
   请把具体炉型、报警码或工艺主题补全到 `canonical_query`，使其脱离对话历史也能独立看懂。
2. 【话题切换防污染】若当前提问开启了完全无关的新话题（例如上一轮问 JSG-1600 ALM-304，
   本轮问松瓷 SC-108），必须设 `is_topic_switched=true`，且严禁把上一轮实体拼进 `canonical_query`！
3. 【工业编号零篡改】所有如 ALM-304、SC-108、JSG-1600、WO-20261217-089、B002 等编号，
   必须逐字原样保留（含连字符与数字），严禁修改、省略或捏造。
4. 【裂变模式与上限】
   - `intent_mode="single"`：问题明确且单一，`sub_queries` 只放 `[canonical_query]`；
   - `intent_mode="synonym_expand"`：单意图但表述极度口语，
     `sub_queries` 给出 2～3 条更书面/专业的同义检索句；
   - `intent_mode="multi_intent"`：一句话包含 2～3 个互不相关的目标（如既问SOP又查工单），
     `sub_queries` 拆解为 2～3 条彼此独立的子问题。
   `sub_queries` 最多只能包含 3 条，且每条都必须简短清晰。"""


class ChatTurn(BaseModel):
    """精简对话历史单轮记录，仅保留 role 与短正文，避免把整段 RAG 证据塞进改写 Prompt。"""

    role: Literal["user", "assistant"]
    content: str


class RewriteLLMOutput(BaseModel):
    """LLM 结构化改写输出契约。

    注意：字段上刻意不写 min_length/max_length 约束，防止部分中转/国产严格 JSON Schema 网关
    拒绝非基础关键字；非空与截断校验统一在 Python 后处理里完成。
    """

    model_config = ConfigDict(extra="forbid")

    canonical_query: str
    is_topic_switched: bool
    intent_mode: Literal["single", "synonym_expand", "multi_intent"]
    sub_queries: list[str]


class QueryRewriteResult(BaseModel):
    """查询改写最终回执（完整保留路由分支、编号修复标记与实测耗时/Token 统计）。"""

    original_query: str
    canonical_query: str
    sub_queries: list[str]
    route_mode: Literal["bypass", "single_rewrite", "synonym_expand", "multi_intent", "fallback"]
    is_topic_switched: bool = False
    bypassed_llm: bool = False
    used_fallback: bool = False
    preserved_codes: list[str] = Field(default_factory=list)
    missing_codes_repaired: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    usage_reasoning_tokens: int | None = None


class SubQueryHitGroup(BaseModel):
    """单个子查询及其对应的粗排候选列表（供多意图精排时“各自子问打自己的池子”）。"""

    sub_query: str
    hits: list[RetrievedChild]


class MultiQueryRetrievalResult(BaseModel):
    """查询改写 + 并发混合粗排 + 合并后的统一输出。"""

    rewrite: QueryRewriteResult
    candidates: list[RetrievedChild]
    sub_query_groups: list[SubQueryHitGroup]


RewriteCaller = Callable[[str, list[ChatTurn]], Awaitable[RewriteLLMOutput]]


def extract_industrial_codes(text: str) -> list[str]:
    """按出现顺序提取文本中的工业编号（大小写无关去重，保留首次出现的原始写法）。"""
    codes: list[str] = []
    seen_lower: set[str] = set()
    for match in _INDUSTRIAL_CODE_RE.finditer(text):
        raw = match.group(0)
        key = raw.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            codes.append(raw)
    return codes


def ensure_codes_preserved(original_query: str, target_query: str) -> tuple[str, bool]:
    """校验原句中的工业编号是否完整保留在目标查询中；若丢失则补回末尾。"""
    original_codes = extract_industrial_codes(original_query)
    if not original_codes:
        return target_query, False

    target_lower = target_query.lower()
    missing = [code for code in original_codes if code.lower() not in target_lower]
    if not missing:
        return target_query, False

    repaired = f"{target_query.strip()} {' '.join(missing)}".strip()
    return repaired, True


def should_bypass_rewrite(
    question: str,
    chat_history: Sequence[ChatTurn] | None = None,
) -> bool:
    """前置短路门控：判断该问题是否可以零成本跳过 LLM 改写。

    返回 True 代表“安全直通 Day 17 混合检索”：无对话历史、无指代省略、
    无多意图连接词/多问号、无明显极端口语，且为简短完整单问或包含明确工业编号。
    """
    cleaned = question.strip()
    if not cleaned:
        return True

    # 1. 有任意非空历史对话 -> 必须判断是指代追问还是话题切换
    if chat_history and any(turn.content.strip() for turn in chat_history):
        return False

    # 2. 含指代省略线索 -> 需交由模型检查是否能还原
    if any(hint in cleaned for hint in _COREFERENCE_HINTS):
        return False

    # 3. 含多意图连接词或 >= 2 个问号 -> 可能一句话塞了多个问题
    if any(hint in cleaned for hint in _MULTI_INTENT_HINTS):
        return False
    if cleaned.count("？") + cleaned.count("?") >= 2:
        return False

    # 4. 命中极端口语词表 -> 交由 LLM 做同义扩展
    if any(hint in cleaned for hint in _COLLOQUIAL_HINTS):
        return False

    # 5. 满足上述“干净单问”条件：含工业编号或长度 <= 28 字直接短路放行
    if extract_industrial_codes(cleaned) or len(cleaned) <= 28:
        return True

    return False


def merge_quota_allocation(
    per_query_hits: Sequence[Sequence[RetrievedChild]],
    *,
    top_k: int = 30,
) -> list[RetrievedChild]:
    """多意图子查询候选的配额保留合并（Round-Robin + chunk_id 全局去重）。

    为什么不能直接混在一起跑全局 RRF？
    例如“断线处置 SOP”全库有 28 条相似切片，而“B002 上周换锅工单”全库可能只有 1 条记录；
    混在一起截 Top-30 时，高密度 SOP 会挤掉唯一那条工单。配额保留先保证每个子问都拿到
    保底坑位（`top_k // 子问数`），第一轮结束后若仍有空位再按轮询补齐。
    """
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    non_empty = [list(group) for group in per_query_hits if group]
    if not non_empty:
        return []

    base_quota = max(1, top_k // len(non_empty))
    cursors = [0] * len(non_empty)
    taken_per_group = [0] * len(non_empty)
    seen_ids: set[str] = set()
    merged: list[RetrievedChild] = []

    # 第一轮：按轮询为每个子问分配保底配额（去重后计数）
    while len(merged) < top_k:
        progressed = False
        for g_idx, group in enumerate(non_empty):
            if taken_per_group[g_idx] >= base_quota:
                continue
            while cursors[g_idx] < len(group):
                item = group[cursors[g_idx]]
                cursors[g_idx] += 1
                if item.chunk_id in seen_ids:
                    continue
                seen_ids.add(item.chunk_id)
                merged.append(item)
                taken_per_group[g_idx] += 1
                progressed = True
                break
            if len(merged) >= top_k:
                break
        if not progressed:
            break

    # 第二轮：若某子问数据少（如唯一工单只有 1 条），将剩余槽位轮询分给其他有余量的子问
    while len(merged) < top_k:
        progressed = False
        for g_idx, group in enumerate(non_empty):
            while cursors[g_idx] < len(group):
                item = group[cursors[g_idx]]
                cursors[g_idx] += 1
                if item.chunk_id in seen_ids:
                    continue
                seen_ids.add(item.chunk_id)
                merged.append(item)
                progressed = True
                break
            if len(merged) >= top_k:
                break
        if not progressed:
            break

    return merged


def _build_user_prompt(question: str, history: Sequence[ChatTurn]) -> str:
    if not history:
        history_block = "（无历史对话）"
    else:
        lines = [
            f"- {('用户' if t.role == 'user' else '助手')}: {t.content}"
            for t in history
        ]
        history_block = "\n".join(lines)
    return (
        f"最近对话历史：\n{history_block}\n\n"
        f"当前用户提问：\n{question}\n\n"
        "请输出结构化改写 JSON。"
    )


def _extract_usage_tokens(usage: object) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    prompt_toks = getattr(usage, "prompt_tokens", None)
    comp_toks = getattr(usage, "completion_tokens", None)
    reasoning_toks: int | None = None
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        reasoning_toks = getattr(details, "reasoning_tokens", None)
    return prompt_toks, comp_toks, reasoning_toks


class QueryRewriter:
    """面向工业知识库的查询改写与拆解编排器（支持 Mock 回调注入做确定性单测）。"""

    def __init__(
        self,
        *,
        openai_client: openai.AsyncOpenAI | None = None,
        rewrite_caller: RewriteCaller | None = None,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 2.5,
        max_history_turns: int = 6,
        max_turn_chars: int = 300,
        max_sub_queries: int = 3,
    ) -> None:
        if openai_client is None and rewrite_caller is None:
            raise ValueError("必须提供 openai_client 或 rewrite_caller 其中之一")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        if max_sub_queries <= 0:
            raise ValueError("max_sub_queries 必须大于 0")
        self._client = openai_client
        self._rewrite_caller = rewrite_caller
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_history_turns = max_history_turns
        self.max_turn_chars = max_turn_chars
        self.max_sub_queries = max_sub_queries

    def _trim_history(self, chat_history: Sequence[ChatTurn] | None) -> list[ChatTurn]:
        """仅保留最近 N 条精简消息，防止长历史稀释注意力与无谓消耗 Token。"""
        if not chat_history:
            return []
        cleaned: list[ChatTurn] = []
        for turn in chat_history:
            text = turn.content.strip()
            if not text:
                continue
            if len(text) > self.max_turn_chars:
                text = text[: self.max_turn_chars] + "…"
            cleaned.append(ChatTurn(role=turn.role, content=text))
        return cleaned[-self.max_history_turns :]

    async def _call_llm(
        self,
        question: str,
        history: list[ChatTurn],
        eff_timeout: float,
    ) -> tuple[RewriteLLMOutput, tuple[int | None, int | None, int | None]]:
        if self._rewrite_caller is not None:
            return await self._rewrite_caller(question, history), (None, None, None)

        assert self._client is not None
        user_prompt = _build_user_prompt(question, history)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            # 路径 A：优先走原生 strict JSON Schema 解析
            completion = await self._client.chat.completions.parse(
                model=self.model,
                temperature=0.0,
                messages=messages,
                response_format=RewriteLLMOutput,
                timeout=eff_timeout,
            )
            msg = completion.choices[0].message
            if msg.refusal:
                raise ValueError(f"模型拒绝执行查询改写: {msg.refusal}")
            if msg.parsed is None:
                raise ValueError("结构化查询改写返回 None")
            return msg.parsed, _extract_usage_tokens(completion.usage)
        except openai.BadRequestError as exc:
            # 路径 B：部分兼容网关不支持 strict json_schema，优雅降级为 json_object + Schema 提示
            logger.warning(
                "改写模型 %s 不支持 strict parse (%s)，降级为 json_object 模式",
                self.model,
                exc,
            )
            schema_str = json.dumps(RewriteLLMOutput.model_json_schema(), ensure_ascii=False)
            fb_messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        f"{QUERY_REWRITE_SYSTEM_PROMPT}\n\n"
                        "你必须且只能输出严格符合以下 JSON Schema 的 JSON 对象：\n"
                        f"{schema_str}"
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            resp = await self._client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=fb_messages,
                response_format={"type": "json_object"},
                timeout=eff_timeout,
            )
            raw_json = resp.choices[0].message.content or "{}"
            parsed = RewriteLLMOutput.model_validate_json(raw_json)
            return parsed, _extract_usage_tokens(resp.usage)

    def _post_process(
        self,
        original_query: str,
        raw: RewriteLLMOutput,
        *,
        elapsed_ms: float,
        usage: tuple[int | None, int | None, int | None],
    ) -> QueryRewriteResult:
        """执行非空清洗、裂变上限截断与工业编号零丢失校验修复。"""
        original_codes = extract_industrial_codes(original_query)
        canonical = raw.canonical_query.strip() or original_query
        canonical, repaired = ensure_codes_preserved(original_query, canonical)

        # 清洗并去重子查询，上限不超过 max_sub_queries（默认 3）
        dedup_subs: list[str] = []
        seen_sub: set[str] = set()
        for sq in raw.sub_queries:
            cleaned_sq = sq.strip()
            if not cleaned_sq:
                continue
            key = cleaned_sq.lower()
            if key not in seen_sub:
                seen_sub.add(key)
                dedup_subs.append(cleaned_sq)
            if len(dedup_subs) >= self.max_sub_queries:
                break

        if not dedup_subs:
            dedup_subs = [canonical]

        route_mode: Literal["single_rewrite", "synonym_expand", "multi_intent"]
        if raw.intent_mode == "multi_intent" and len(dedup_subs) >= 2:
            route_mode = "multi_intent"
            # 多意图模式：要求所有子问的并集必须覆盖原句中的每一个工业编号
            if original_codes:
                union_lower = " ".join(dedup_subs).lower()
                missing = [c for c in original_codes if c.lower() not in union_lower]
                if missing:
                    dedup_subs[0] = f"{dedup_subs[0]} {' '.join(missing)}".strip()
                    repaired = True
        elif raw.intent_mode == "synonym_expand" and len(dedup_subs) >= 2:
            route_mode = "synonym_expand"
            # 同义扩展模式：确保首条保留核心编号，防止全靠口语改写导致 BM25 失准
            if original_codes:
                dedup_subs[0], sub_repaired = ensure_codes_preserved(original_query, dedup_subs[0])
                repaired = repaired or sub_repaired
        else:
            route_mode = "single_rewrite"
            dedup_subs = [canonical]

        if repaired:
            logger.info("查询改写检测到工业编号缺失并已自动补回: original=%r", original_query)

        return QueryRewriteResult(
            original_query=original_query,
            canonical_query=canonical,
            sub_queries=dedup_subs,
            route_mode=route_mode,
            is_topic_switched=raw.is_topic_switched,
            bypassed_llm=False,
            used_fallback=False,
            preserved_codes=original_codes,
            missing_codes_repaired=repaired,
            latency_ms=elapsed_ms,
            usage_prompt_tokens=usage[0],
            usage_completion_tokens=usage[1],
            usage_reasoning_tokens=usage[2],
        )

    async def rewrite(
        self,
        question: str,
        chat_history: Sequence[ChatTurn] | None = None,
        *,
        bypass_enabled: bool = True,
        timeout_seconds: float | None = None,
    ) -> QueryRewriteResult:
        """执行带短路门控与超时降级的查询改写。"""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("提问内容不能为空")

        trimmed_history = self._trim_history(chat_history)
        if bypass_enabled and should_bypass_rewrite(cleaned_q, trimmed_history):
            return QueryRewriteResult(
                original_query=cleaned_q,
                canonical_query=cleaned_q,
                sub_queries=[cleaned_q],
                route_mode="bypass",
                is_topic_switched=False,
                bypassed_llm=True,
                used_fallback=False,
                preserved_codes=extract_industrial_codes(cleaned_q),
                missing_codes_repaired=False,
                latency_ms=0.0,
            )

        eff_timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds
        start = time.perf_counter()
        try:
            raw_out, usage = await asyncio.wait_for(
                self._call_llm(cleaned_q, trimmed_history, eff_timeout),
                timeout=eff_timeout,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return self._post_process(
                cleaned_q,
                raw_out,
                elapsed_ms=elapsed_ms,
                usage=usage,
            )
        except Exception as exc:
            # 重要：Python 3.12 中 asyncio.CancelledError 继承自 BaseException，不会被这里吞掉
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.warning(
                "查询改写失败或超时（%.1fms），优雅回退原句检索: %s: %s",
                elapsed_ms,
                type(exc).__name__,
                exc,
            )
            return QueryRewriteResult(
                original_query=cleaned_q,
                canonical_query=cleaned_q,
                sub_queries=[cleaned_q],
                route_mode="fallback",
                is_topic_switched=False,
                bypassed_llm=False,
                used_fallback=True,
                preserved_codes=extract_industrial_codes(cleaned_q),
                missing_codes_repaired=False,
                latency_ms=elapsed_ms,
            )


class MultiQueryRetriever:
    """并发多路混合粗排编排器：复用 HybridRetriever + 并发限流 + 同义融合/配额合并。"""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        query_rewriter: QueryRewriter | None = None,
        max_concurrency: int = 3,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency 必须大于 0")
        self._hybrid = hybrid_retriever
        self._rewriter = query_rewriter
        self._max_concurrency = max_concurrency

    async def retrieve_with_rewrite(
        self,
        rewrite: QueryRewriteResult,
        *,
        top_k: int = 30,
        per_query_dense_top_k: int = 20,
        per_query_sparse_top_k: int = 20,
        dense_score_threshold: float | None = 0.25,
        rrf_k: int = 60,
        qdrant_filter: models.Filter | None = None,
        bm25_filter: MetadataFilter | None = None,
    ) -> MultiQueryRetrievalResult:
        """复用已产出的 `QueryRewriteResult` 执行并发混合粗排，避免重复调用改写 LLM。"""
        queries = rewrite.sub_queries or [rewrite.canonical_query]
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _run_one(sub_q: str) -> SubQueryHitGroup:
            async with semaphore:
                fused = await self._hybrid.retrieve(
                    sub_q,
                    top_k=top_k,
                    dense_top_k=per_query_dense_top_k,
                    sparse_top_k=per_query_sparse_top_k,
                    dense_score_threshold=dense_score_threshold,
                    rrf_k=rrf_k,
                    # 所有裂变子查询必须 100% 透传权限过滤器，杜绝任意一条子路成为越权漏洞
                    qdrant_filter=qdrant_filter,
                    bm25_filter=bm25_filter,
                )
                return SubQueryHitGroup(sub_query=sub_q, hits=to_retrieved_children(fused))

        groups = list(await asyncio.gather(*(_run_one(q) for q in queries)))

        if len(groups) == 1:
            merged = groups[0].hits[:top_k]
        elif rewrite.route_mode == "multi_intent":
            # 多意图拆解：必须使用配额保留，防止高频 SOP 挤掉唯一工单记录
            merged = merge_quota_allocation([g.hits for g in groups], top_k=top_k)
        else:
            # 同义改写扩展：多路找同一件事，复用 RRF 利用“多路共振”置顶共识切片
            ranked_lists = {f"mq_{idx}": g.hits for idx, g in enumerate(groups)}
            fused_all = reciprocal_rank_fusion(ranked_lists, k=rrf_k, top_k=top_k)
            merged = to_retrieved_children(fused_all)

        return MultiQueryRetrievalResult(
            rewrite=rewrite,
            candidates=merged,
            sub_query_groups=groups,
        )

    async def retrieve(
        self,
        question: str,
        chat_history: Sequence[ChatTurn] | None = None,
        *,
        top_k: int = 30,
        per_query_dense_top_k: int = 20,
        per_query_sparse_top_k: int = 20,
        dense_score_threshold: float | None = 0.25,
        rrf_k: int = 60,
        qdrant_filter: models.Filter | None = None,
        bm25_filter: MetadataFilter | None = None,
        bypass_rewrite: bool = True,
    ) -> MultiQueryRetrievalResult:
        """端到端执行：先改写分流 -> 再并发多路粗排 -> 最后按策略合并 Top-30。"""
        if self._rewriter is not None:
            rewrite_res = await self._rewriter.rewrite(
                question,
                chat_history,
                bypass_enabled=bypass_rewrite,
            )
        else:
            cleaned_q = question.strip()
            if not cleaned_q:
                raise ValueError("提问内容不能为空")
            rewrite_res = QueryRewriteResult(
                original_query=cleaned_q,
                canonical_query=cleaned_q,
                sub_queries=[cleaned_q],
                route_mode="bypass",
                bypassed_llm=True,
                preserved_codes=extract_industrial_codes(cleaned_q),
            )

        return await self.retrieve_with_rewrite(
            rewrite_res,
            top_k=top_k,
            per_query_dense_top_k=per_query_dense_top_k,
            per_query_sparse_top_k=per_query_sparse_top_k,
            dense_score_threshold=dense_score_threshold,
            rrf_k=rrf_k,
            qdrant_filter=qdrant_filter,
            bm25_filter=bm25_filter,
        )
