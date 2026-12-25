from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
from qdrant_client import AsyncQdrantClient, models

from solar_cz_ai.rag.bm25_retriever import BM25Index, MetadataFilter
from solar_cz_ai.rag.embedder import HashEmbeddingClient
from solar_cz_ai.rag.hybrid_retriever import HybridRetriever
from solar_cz_ai.rag.query_rewriter import (
    ChatTurn,
    MultiQueryRetriever,
    QueryRewriter,
    RewriteLLMOutput,
    ensure_codes_preserved,
    extract_industrial_codes,
    merge_quota_allocation,
    should_bypass_rewrite,
)
from solar_cz_ai.rag.vector_store import QdrantVectorStore, RetrievedChild
from solar_cz_ai.schemas.rag_chunk import ChildChunk, make_deterministic_uuid


def _make_hit(
    cid: str,
    score: float = 0.5,
    *,
    parent_id: str | None = None,
) -> RetrievedChild:
    return RetrievedChild(
        chunk_id=cid,
        parent_id=parent_id or f"p_{cid}",
        doc_id=f"d_{cid}",
        source_file="sop.pdf",
        section_path="1.1 工艺",
        page_no=1,
        raw_text=f"text-{cid}",
        score=score,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )


def _make_child(
    key: str,
    text: str,
    *,
    clearance_level: str = "L1_PUBLIC",
    clearance_rank: int = 1,
    workshop_scope: str = "ALL",
) -> ChildChunk:
    return ChildChunk(
        chunk_id=make_deterministic_uuid(f"qr:{key}"),
        parent_id=make_deterministic_uuid(f"qr_p:{key}"),
        doc_id=f"doc_{key}",
        source_file="sop.pdf",
        chunk_index=0,
        section_path="1.1 测试",
        block_type="text",
        page_no=1,
        raw_text=text,
        embedding_text=f"[sop.pdf | 1.1 测试]\n{text}",
        token_count=len(text),
        department="process_dept",
        clearance_level=clearance_level,  # type: ignore[arg-type]
        clearance_rank=clearance_rank,
        workshop_scope=workshop_scope,  # type: ignore[arg-type]
    )


def test_extract_and_preserve_industrial_codes() -> None:
    q = "晶盛 JSG-1600 的 ALM-304 与工单 wo-20261217-089（炉台 B002，再提一次 alm-304）"
    assert extract_industrial_codes(q) == ["JSG-1600", "ALM-304", "wo-20261217-089", "B002"]

    repaired, did_repair = ensure_codes_preserved(
        "ALM-304 密封圈换完保压多久？",
        "副室密封圈更换后保压时间要求",
    )
    assert did_repair is True
    assert "ALM-304" in repaired

    unchanged, did_repair_2 = ensure_codes_preserved(
        "ALM-304 怎么处理？",
        "晶盛 alm-304 处理规程",
    )
    assert did_repair_2 is False
    assert unchanged == "晶盛 alm-304 处理规程"


def test_should_bypass_rewrite_gating() -> None:
    # 单轮明确编号 / 简短完整问 -> 直接短路放行
    assert should_bypass_rewrite("报警码 ALM-304 怎么处理？") is True
    assert should_bypass_rewrite("查工单 WO-20261217-089") is True
    assert should_bypass_rewrite("炉膛降温到多少可以停炉检修？") is True

    # 多轮对话 -> 必须走改写判断（指代消解或话题切换）
    history = [ChatTurn(role="user", content="JSG-1600 报 ALM-304 怎么处理？")]
    assert should_bypass_rewrite("松瓷 SC-108 是什么报警？", history) is False

    # 含指代词 -> 不短路
    assert should_bypass_rewrite("那它换完要保压多久？") is False

    # 多意图连接词 / 多问号 -> 不短路
    assert should_bypass_rewrite("拉晶断线怎么处置，顺便查 B002 换锅工单") is False
    assert should_bypass_rewrite("ALM-304 怎么查？SC-108 怎么查？") is False

    # 明显极端口语 -> 不短路
    assert should_bypass_rewrite("晶棒拉一半棱线突然没了怎么办？") is False


async def test_rewriter_history_trim_topic_switch_and_code_repair() -> None:
    captured_history: list[ChatTurn] = []

    async def fake_caller(question: str, history: list[ChatTurn]) -> RewriteLLMOutput:
        captured_history.extend(history)
        return RewriteLLMOutput(
            canonical_query="副室密封圈更换后的保压时间要求",  # 故意漏掉原句中的 ALM-304
            is_topic_switched=False,
            intent_mode="single",
            sub_queries=["副室密封圈更换后的保压时间要求"],
        )

    rewriter = QueryRewriter(
        rewrite_caller=fake_caller,
        max_history_turns=2,
        max_turn_chars=15,
    )
    long_history = [
        ChatTurn(role="user", content="很早以前的废话1"),
        ChatTurn(role="assistant", content="很早以前的回答1"),
        ChatTurn(role="user", content="A" * 40),
        ChatTurn(role="assistant", content="B" * 10),
    ]
    res = await rewriter.rewrite("ALM-304 它换完要保压多久？", long_history)

    # 仅保留最近 2 轮且超长单轮被截断
    assert len(captured_history) == 2
    assert captured_history[0].content.endswith("…")
    assert len(captured_history[0].content) == 16
    assert res.bypassed_llm is False
    assert res.used_fallback is False
    assert res.missing_codes_repaired is True
    assert "ALM-304" in res.canonical_query
    assert res.route_mode == "single_rewrite"

    # 话题切换场景：保留新话题编号、不混入旧实体
    async def topic_switch_caller(question: str, history: list[ChatTurn]) -> RewriteLLMOutput:
        return RewriteLLMOutput(
            canonical_query="松瓷 SC-108 是什么报警？",
            is_topic_switched=True,
            intent_mode="single",
            sub_queries=["松瓷 SC-108 是什么报警？"],
        )

    sw_res = await QueryRewriter(rewrite_caller=topic_switch_caller).rewrite(
        "松瓷 SC-108 是什么报警？",
        [ChatTurn(role="user", content="JSG-1600 报 ALM-304 怎么处理？")],
    )
    assert sw_res.is_topic_switched is True
    assert "JSG-1600" not in sw_res.canonical_query
    assert "SC-108" in sw_res.canonical_query


async def test_rewriter_timeout_and_error_fallback() -> None:
    async def slow_caller(question: str, history: list[ChatTurn]) -> RewriteLLMOutput:
        await asyncio.sleep(0.3)
        return RewriteLLMOutput(
            canonical_query="不会返回",
            is_topic_switched=False,
            intent_mode="single",
            sub_queries=["不会返回"],
        )

    res_timeout = await QueryRewriter(
        rewrite_caller=slow_caller,
        timeout_seconds=0.05,
    ).rewrite("那它换完要保压多久？")
    assert res_timeout.used_fallback is True
    assert res_timeout.route_mode == "fallback"
    assert res_timeout.canonical_query == "那它换完要保压多久？"

    async def boom_caller(question: str, history: list[ChatTurn]) -> RewriteLLMOutput:
        raise RuntimeError("模拟上游 503")

    res_err = await QueryRewriter(rewrite_caller=boom_caller).rewrite("那它换完要保压多久？")
    assert res_err.used_fallback is True
    assert res_err.sub_queries == ["那它换完要保压多久？"]


async def test_rewriter_strict_parse_and_bad_request_json_fallback() -> None:
    # 1) 正常 strict parse 路径 + usage token 提取
    parsed_obj = RewriteLLMOutput(
        canonical_query="晶盛 JSG-1600 ALM-304 保压时间",
        is_topic_switched=False,
        intent_mode="single",
        sub_queries=["晶盛 JSG-1600 ALM-304 保压时间"],
    )
    parse_mock = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(refusal=None, parsed=parsed_obj))],
            usage=SimpleNamespace(
                prompt_tokens=80,
                completion_tokens=40,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=12),
            ),
        )
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=parse_mock))
    )
    res_ok = await QueryRewriter(openai_client=fake_client).rewrite(  # type: ignore[arg-type]
        "那它要保压多久？"
    )
    assert res_ok.usage_prompt_tokens == 80
    assert res_ok.usage_reasoning_tokens == 12
    assert res_ok.route_mode == "single_rewrite"

    # 2) BadRequestError（不支持 strict schema）-> 自动降级 json_object
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp_400 = httpx.Response(400, request=req)
    parse_400 = AsyncMock(
        side_effect=openai.BadRequestError(
            "strict schema unsupported", response=resp_400, body=None
        )
    )
    create_json = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"canonical_query":"拉晶断线处置及 B002 工单",'
                            '"is_topic_switched":false,'
                            '"intent_mode":"multi_intent",'
                            '"sub_queries":["等径拉晶断线处置 SOP","B002 换锅工单",'
                            '"多余第3条","超限第4条"]}'
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=90, completion_tokens=50),
        )
    )
    fb_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=parse_400, create=create_json))
    )
    res_fb = await QueryRewriter(openai_client=fb_client, max_sub_queries=3).rewrite(  # type: ignore[arg-type]
        "拉晶断线怎么处置，顺便查 B002 换锅工单"
    )
    assert res_fb.route_mode == "multi_intent"
    assert len(res_fb.sub_queries) == 3  # 严格截断至 <= 3 条
    assert create_json.await_count == 1


def test_merge_quota_allocation_protects_rare_work_order() -> None:
    # 模拟“断线 SOP”占满 28 条，而“B002 换锅工单”全库只有 1 条
    sop_hits = [_make_hit(f"sop_{i:02d}", score=0.9 - i * 0.01) for i in range(28)]
    wo_hits = [_make_hit("wo_089", score=0.8)]
    # 重复切片用于验证去重
    spec_hits = [_make_hit("sop_00", score=0.7), _make_hit("jsg_1800", score=0.75)]

    merged = merge_quota_allocation([sop_hits, wo_hits, spec_hits], top_k=10)
    merged_ids = [h.chunk_id for h in merged]
    assert len(merged) == 10
    assert len(merged_ids) == len(set(merged_ids))
    # 稀缺的唯一工单与机型参数必须保底进榜！
    assert "wo_089" in merged_ids
    assert "jsg_1800" in merged_ids


async def test_multi_query_retriever_propagates_rbac_filters() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        embedder = HashEmbeddingClient(dimension=64)
        vstore = QdrantVectorStore(qdrant, "day18_mq_rbac")
        await vstore.ensure_collection(vector_size=64)

        c_pub = _make_child(
            "pub",
            "等径拉晶位错断线处理公开规程",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
        )
        c_wo = _make_child(
            "wo",
            "B002 上周更换石英坩埚公开工单",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
        )
        c_sec = _make_child(
            "sec",
            "B002 核心高密配方调整工单",
            clearance_level="L3_PROCESS_SECRET",
            clearance_rank=3,
            workshop_scope="WS-02",
        )
        children = [c_pub, c_wo, c_sec]
        vecs = await embedder.embed_texts([c.embedding_text for c in children])
        await vstore.upsert_children(children, vecs)

        bm25 = BM25Index()
        bm25.add_children(children)
        hybrid = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)

        async def mq_caller(q: str, history: list[ChatTurn]) -> RewriteLLMOutput:
            return RewriteLLMOutput(
                canonical_query=q,
                is_topic_switched=False,
                intent_mode="multi_intent",
                sub_queries=["等径拉晶断线处理", "B002 工单"],
            )

        mq = MultiQueryRetriever(
            hybrid_retriever=hybrid,
            query_rewriter=QueryRewriter(rewrite_caller=mq_caller),
            max_concurrency=2,
        )
        l1_qdrant_filter = models.Filter(
            must=[models.FieldCondition(key="clearance_rank", range=models.Range(lte=1))]
        )
        l1_bm25_filter = MetadataFilter(max_clearance_rank=1, allowed_workshops=["WS-01"])

        res = await mq.retrieve(
            "拉晶断线怎么处置，顺便查 B002 工单",
            top_k=6,
            dense_score_threshold=0.0,
            qdrant_filter=l1_qdrant_filter,
            bm25_filter=l1_bm25_filter,
        )
        assert res.rewrite.route_mode == "multi_intent"
        assert len(res.sub_query_groups) == 2
        assert all(c.clearance_rank <= 1 for c in res.candidates)
        assert c_sec.chunk_id not in {c.chunk_id for c in res.candidates}
    finally:
        await qdrant.close()
