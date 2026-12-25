from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from solar_cz_ai.rag.bm25_retriever import BM25Index
from solar_cz_ai.rag.chunker import ParentChildChunker
from solar_cz_ai.rag.embedder import HashEmbeddingClient
from solar_cz_ai.rag.hybrid_retriever import HybridRetriever
from solar_cz_ai.rag.native_rag import REFUSAL_MESSAGE, NativeRAGPipeline
from solar_cz_ai.rag.parent_store import SQLiteParentStore
from solar_cz_ai.rag.query_rewriter import (
    ChatTurn,
    QueryRewriter,
    RewriteLLMOutput,
    SubQueryHitGroup,
)
from solar_cz_ai.rag.reranker import (
    LexicalCrossReranker,
    OpenAICompatibleReranker,
    RerankPipeline,
    RerankScoreItem,
    format_rerank_document,
    limit_candidates_per_parent,
    sigmoid,
)
from solar_cz_ai.rag.vector_store import (
    QdrantVectorStore,
    RetrievedChild,
    ingest_chunking_result,
)
from solar_cz_ai.schemas.rag_chunk import DocAccessMeta
from solar_cz_ai.scripts.bench_hybrid_retrieval import ConceptSemanticEmbedder
from solar_cz_ai.scripts.bench_rerank_pipeline import (
    compute_ndcg_at_k,
    compute_precision_at_k,
    run_rerank_benchmark,
)


def _hit(
    cid: str,
    text: str,
    score: float,
    *,
    parent_id: str | None = None,
    source_file: str = "jsg_alarm.pdf",
    section_path: str = "4.1 加热供电",
) -> RetrievedChild:
    return RetrievedChild(
        chunk_id=cid,
        parent_id=parent_id or f"p_{cid}",
        doc_id=f"d_{cid}",
        source_file=source_file,
        section_path=section_path,
        page_no=1,
        raw_text=text,
        score=score,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )


def test_sigmoid_anchors_and_numerical_stability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5, abs=1e-4)
    assert sigmoid(4.0) == pytest.approx(0.9820, abs=1e-4)
    assert sigmoid(-3.0) == pytest.approx(0.0474, abs=1e-4)
    # 极端大负数/大整数绝不能触发 OverflowError
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(1000.0) == 1.0


def test_preprocess_prefix_and_parent_quota_limit() -> None:
    c1 = _hit("c1", "第一段内容", 0.9, parent_id="p_table")
    c2 = _hit("c2", "第二段内容", 0.85, parent_id="p_table")
    c3 = _hit("c3", "第三段内容（同父块第3条应剔除）", 0.8, parent_id="p_table")
    c4 = _hit("c4", "其他章节内容", 0.7, parent_id="p_other")

    limited = limit_candidates_per_parent([c1, c1, c2, c3, c4], max_per_parent=2, max_total=10)
    assert [c.chunk_id for c in limited] == ["c1", "c2", "c4"]

    doc_text = format_rerank_document(c1, max_chars=100)
    assert doc_text.startswith("[jsg_alarm.pdf | 4.1 加热供电]\n第一段内容")
    assert len(format_rerank_document(_hit("cx", "字" * 500, 0.5), max_chars=30)) == 30


async def test_openai_compatible_reranker_parses_all_real_provider_shapes() -> None:
    # 1) qwen3-reranker-8b 实测格式：带 document 字符串与 usage
    def qwen_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/rerank"
        return httpx.Response(
            200,
            json={
                "id": "as-test",
                "object": "reranker_list",
                "model": "qwen3-reranker-8b",
                "results": [
                    {"document": "SC-108", "relevance_score": 0.0164, "index": 1},
                    {"document": "ALM-304", "relevance_score": 0.9841, "index": 0},
                ],
                "usage": {"prompt_tokens": 195, "total_tokens": 195},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(qwen_handler)) as hc:
        rr = OpenAICompatibleReranker(
            api_key="test-key",
            base_url="https://aihubmix.com/v1",
            model="qwen3-reranker-8b",
            http_client=hc,
        )
        items = await rr.score("ALM-304 怎么处理", ["ALM-304", "SC-108"])
        assert [(i.index, i.relevance_score) for i in items] == [(0, 0.9841), (1, 0.0164)]

    # 2) cohere-rerank-v4.0-fast 实测格式：无 document/usage，带 meta.billed_units
    def cohere_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cohere-test",
                "results": [
                    {"index": 0, "relevance_score": 0.78106356},
                    {"index": 1, "relevance_score": 0.2890505},
                ],
                "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": 1}},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(cohere_handler)) as hc:
        rr = OpenAICompatibleReranker(
            api_key="test-key",
            base_url="https://aihubmix.com/v1",
            model="cohere-rerank-v4.0-fast",
            http_client=hc,
        )
        items = await rr.score("ALM-304 怎么处理", ["ALM-304", "SC-108"])
        assert items[0].index == 0
        assert items[0].relevance_score == pytest.approx(0.78106356)

    # 3) jina-reranker-v3 实测格式：允许负数 relevance_score！
    def jina_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jina-reranker-v3",
                "object": "list",
                "usage": {"total_tokens": 210},
                "results": [
                    {"index": 0, "relevance_score": 0.45791667},
                    {"index": 1, "relevance_score": -0.09245035},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(jina_handler)) as hc:
        rr = OpenAICompatibleReranker(
            api_key="test-key",
            base_url="https://aihubmix.com/v1",
            model="jina-reranker-v3",
            http_client=hc,
        )
        items = await rr.score("ALM-304 怎么处理", ["ALM-304", "SC-108"])
        assert items[1].relevance_score == pytest.approx(-0.09245035)

    # 4) DashScope 原生格式（gte-rerank-v2）：嵌套 input/parameters 请求 & output.results 响应
    def dashscope_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "input" in body and "parameters" in body
        assert body["input"]["query"] == "ALM-304"
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.12},
                        {"index": 0, "relevance_score": 0.89},
                    ]
                },
                "usage": {"total_tokens": 48},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(dashscope_handler)) as hc:
        rr = OpenAICompatibleReranker(
            api_key="test-key",
            base_url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank",
            endpoint_path="/text-rerank",
            model="gte-rerank-v2",
            api_style="dashscope_native",
            http_client=hc,
        )
        items = await rr.score("ALM-304", ["ALM-304", "SC-108"])
        assert [(i.index, i.relevance_score) for i in items] == [(0, 0.89), (1, 0.12)]


async def test_rerank_pipeline_fallback_threshold_and_multi_intent() -> None:
    c_wrong = _hit("alm_413", "晶盛报警码 ALM-413：加热电源水冷流量不足。", 0.032)
    c_right = _hit("alm_412", "晶盛报警码 ALM-412：加热器三相电流不平衡超过 8%。", 0.031)

    # 1) 超时优雅降级回退粗排顺序
    class SlowReranker:
        model_name = "slow-mock"

        async def score(
            self,
            query: str,
            documents: list[str],
            *,
            top_n: int | None = None,
            timeout_seconds: float | None = None,
        ) -> list[RerankScoreItem]:
            await asyncio.sleep(0.3)
            return []

    fb_out = await RerankPipeline(client=SlowReranker(), timeout_seconds=0.05).rerank(
        "ALM-412 电源三相不均怎么查？",
        [c_wrong, c_right],
        top_k=2,
    )
    assert fb_out.used_fallback is True
    assert [r.child.chunk_id for r in fb_out.items] == ["alm_413", "alm_412"]

    # 2) HTTP 500 优雅降级
    def err_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_500)) as hc:
        err_rr = OpenAICompatibleReranker(
            api_key="k",
            base_url="https://example.com/v1",
            http_client=hc,
        )
        out_500 = await RerankPipeline(client=err_rr).rerank("q", [c_wrong, c_right], top_k=2)
        assert out_500.used_fallback is True

    # 3) 全部低于门槛 -> all_below_threshold=True 且 items 为空
    class LowScoreReranker:
        model_name = "low-mock"

        async def score(
            self,
            query: str,
            documents: list[str],
            *,
            top_n: int | None = None,
            timeout_seconds: float | None = None,
        ) -> list[RerankScoreItem]:
            return [RerankScoreItem(index=i, relevance_score=-5.0) for i in range(len(documents))]

    low_out = await RerankPipeline(client=LowScoreReranker(), apply_sigmoid=True).rerank(
        "火星拉晶口令",
        [c_wrong, c_right],
        top_k=2,
        min_score_threshold=0.35,
    )
    assert low_out.used_fallback is False
    assert low_out.all_below_threshold is True
    assert low_out.items == []
    assert low_out.filtered_out_count == 2

    # 4) 多意图精排：每个子问分别给自己候选池打分，保证两路各进榜首
    c_sop = _hit("sop", "等径阶段发生位错或晶棱消失（断线）应立即提速拉升化晶。", 0.03)
    c_wo = _hit("wo", "工单 WO-20261217-089：炉台 B002 上周已更换石英坩埚。", 0.02)
    mi_out = await RerankPipeline(
        client=LexicalCrossReranker(),
        apply_sigmoid=True,
    ).rerank_multi_intent(
        [
            SubQueryHitGroup(sub_query="拉晶断线怎么处置", hits=[c_wo, c_sop]),
            SubQueryHitGroup(sub_query="B002 上周换锅工单", hits=[c_sop, c_wo]),
        ],
        top_k=2,
    )
    assert [r.child.chunk_id for r in mi_out.items] == ["sop", "wo"]


async def test_native_rag_pipeline_with_rewriter_and_reranker(tmp_path: Path) -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        embedder = HashEmbeddingClient(dimension=64)
        vstore = QdrantVectorStore(qdrant, "day18_full_rag")
        pstore = SQLiteParentStore(tmp_path / "parents.sqlite3")
        chunker = ParentChildChunker()

        doc_a = chunker.chunk_markdown(
            "# 4.1 加热供电\n晶盛报警码 ALM-412：加热器三相电流不平衡超过 8%，排查石墨电极螺栓。",
            DocAccessMeta(doc_id="d_412", source_file="jsg_alarm.pdf"),
        )
        doc_b = chunker.chunk_markdown(
            "# 4.2 加热供电\n晶盛报警码 ALM-413：加热电源水冷流量不足，清理板式换热器过滤网。",
            DocAccessMeta(doc_id="d_413", source_file="jsg_alarm.pdf"),
        )
        await ingest_chunking_result(
            doc_a, embedder=embedder, vector_store=vstore, parent_store=pstore
        )
        await ingest_chunking_result(
            doc_b, embedder=embedder, vector_store=vstore, parent_store=pstore
        )

        bm25 = BM25Index()
        bm25.add_children(doc_a.children + doc_b.children)
        hybrid = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)

        async def mock_rewrite(q: str, history: list[ChatTurn]) -> RewriteLLMOutput:
            return RewriteLLMOutput(
                canonical_query="ALM-412 电源三相不均怎么查？",
                is_topic_switched=False,
                intent_mode="single",
                sub_queries=["ALM-412 电源三相不均怎么查？"],
            )

        captured_prompts: list[str] = []

        async def mock_llm(messages: list[dict[str, str]]) -> str:
            captured_prompts.append(messages[1]["content"])
            return "排查石墨电极紧固螺栓 [来源: jsg_alarm.pdf#P1]。"

        rag = NativeRAGPipeline(
            embedder=embedder,
            vector_store=vstore,
            parent_store=pstore,
            hybrid_retriever=hybrid,
            query_rewriter=QueryRewriter(rewrite_caller=mock_rewrite),
            reranker=RerankPipeline(client=LexicalCrossReranker(), apply_sigmoid=True),
            llm_caller=mock_llm,
        )

        # 多轮追问 -> 改写补全 ALM-412 -> 精排将 ALM-412 排第 #1
        ans = await rag.answer(
            "它电源三相不均怎么查？",
            chat_history=[ChatTurn(role="user", content="晶盛 ALM-412 是什么报警？")],
            top_k=2,
            score_threshold=0.0,
            rerank_min_score=0.35,
        )
        assert ans.used_fallback_refusal is False
        assert ans.rewritten_query == "ALM-412 电源三相不均怎么查？"
        assert ans.rerank_used is True
        assert ans.rerank_fallback is False
        assert "ALM-412" in ans.citations[0].snippet
        assert "ALM-412 电源三相不均怎么查？" in captured_prompts[0]

        # 精排门槛过高导致全滤空 -> 确定性拒答，绝不额外调 LLM
        ref_ans = await rag.answer(
            "ALM-412 怎么查？",
            top_k=2,
            score_threshold=0.0,
            rerank_min_score=0.9999,
        )
        assert ref_ans.used_fallback_refusal is True
        assert ref_ans.answer == REFUSAL_MESSAGE
        assert len(captured_prompts) == 1
    finally:
        await qdrant.close()


def test_ndcg_and_precision_match_hand_calculation() -> None:
    # 对齐 Day 18-02 讲义手算示例：rel_map = {a: 2, b: 1, c: 0}
    rel_map = {"a": 2, "b": 1, "c": 0}
    assert compute_ndcg_at_k(["a", "b", "c"], rel_map, k=3) == pytest.approx(1.000, abs=1e-3)
    assert compute_ndcg_at_k(["c", "b", "a"], rel_map, k=3) == pytest.approx(0.620, abs=1e-3)
    assert compute_precision_at_k(["a", "c", "b", "x", "y"], rel_map, k=5) == pytest.approx(0.4)


async def test_offline_rerank_benchmark_improves_top1_and_ndcg() -> None:
    report = await run_rerank_benchmark(
        ConceptSemanticEmbedder(),
        LexicalCrossReranker(),
        mode_label="test",
        apply_sigmoid=True,
    )
    assert report.rerank_metrics.recall_at_1 > report.coarse_metrics.recall_at_1
    assert report.rerank_metrics.mrr > report.coarse_metrics.mrr
    assert report.rerank_metrics.ndcg_at_5 > report.coarse_metrics.ndcg_at_5
