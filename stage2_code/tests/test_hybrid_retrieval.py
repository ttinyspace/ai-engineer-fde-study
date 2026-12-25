from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient, models

from solar_cz_ai.rag.bm25_retriever import BM25Index, MetadataFilter, SolarTokenizer
from solar_cz_ai.rag.chunker import ParentChildChunker
from solar_cz_ai.rag.embedder import HashEmbeddingClient
from solar_cz_ai.rag.hybrid_retriever import (
    HybridRetriever,
    QdrantNativeHybridStore,
    reciprocal_rank_fusion,
)
from solar_cz_ai.rag.mineru_loader import load_mineru_json
from solar_cz_ai.rag.native_rag import REFUSAL_MESSAGE, NativeRAGPipeline
from solar_cz_ai.rag.parent_store import SQLiteParentStore
from solar_cz_ai.rag.vector_store import (
    QdrantVectorStore,
    RetrievedChild,
    ingest_chunking_result,
)
from solar_cz_ai.schemas.rag_chunk import (
    ChildChunk,
    DocAccessMeta,
    make_deterministic_uuid,
)
from solar_cz_ai.scripts.bench_hybrid_retrieval import (
    ConceptSemanticEmbedder,
    run_benchmark,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sms_api_mineru_4_4_6.json"


def _make_child(
    key: str,
    text: str,
    *,
    doc_id: str = "doc_1",
    source_file: str = "alarm.pdf",
    clearance_level: str = "L1_PUBLIC",
    clearance_rank: int = 1,
    workshop_scope: str = "ALL",
    page_no: int = 1,
) -> ChildChunk:
    return ChildChunk(
        chunk_id=make_deterministic_uuid(f"test:{key}"),
        parent_id=make_deterministic_uuid(f"test_p:{key}"),
        doc_id=doc_id,
        source_file=source_file,
        chunk_index=0,
        section_path="1.1 测试章节",
        block_type="text",
        page_no=page_no,
        raw_text=text,
        embedding_text=f"[{source_file} | 1.1 测试章节]\n{text}",
        token_count=len(text),
        department="process_dept",
        clearance_level=clearance_level,  # type: ignore[arg-type]
        clearance_rank=clearance_rank,
        workshop_scope=workshop_scope,  # type: ignore[arg-type]
    )


def _make_retrieved(cid: str, score: float, parent_id: str = "p1") -> RetrievedChild:
    return RetrievedChild(
        chunk_id=cid,
        parent_id=parent_id,
        doc_id="d1",
        source_file="alarm.pdf",
        page_no=1,
        raw_text=f"raw-{cid}",
        score=score,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )


def test_solar_tokenizer_preserves_codes_and_domain_words() -> None:
    tok = SolarTokenizer()
    tokens = tok.tokenize(
        "请问晶盛JSG-1600单晶炉B002报ALM-304真空泄漏和WO-20261217-089怎么处理？",
        for_search=False,
    )
    assert "jsg-1600" in tokens
    assert "alm-304" in tokens
    assert "wo-20261217-089" in tokens
    assert "b002" in tokens
    assert "单晶炉" in tokens
    assert "真空泄漏" in tokens
    # 停用词被过滤
    assert "请问" not in tokens
    assert "怎么" not in tokens
    assert "处理" not in tokens

    sc_tokens = tok.tokenize("松瓷 SC-108 热偶异常，需要停炉降速", for_search=False)
    assert "sc-108" in sc_tokens
    # 关键动作动词绝不误删
    assert "停炉" in sc_tokens


def test_bm25_exact_match_zero_overlap_ghost_cleanup_and_rbac() -> None:
    index = BM25Index()
    c1 = _make_child("c1", "晶盛 ALM-304 副室真空泄漏，检查氟胶圈。", doc_id="d_pub")
    c2 = _make_child("c2", "松瓷 SC-108 炉底热偶断偶异常。", doc_id="d_pub")
    c3 = _make_child(
        "c3",
        "ALM-304 高密配方微调参数仅限工艺工程师查看。",
        doc_id="d_secret",
        clearance_level="L3_PROCESS_SECRET",
        clearance_rank=3,
        workshop_scope="WS-02",
    )
    c4 = _make_child("c4", "常规拉晶等径速度稳定维护说明。", doc_id="d_other")
    c5 = _make_child("c5", "冷却水流量与换热器清理步骤。", doc_id="d_other2")

    index.add_children([c1, c2, c3, c4, c5])
    assert index.chunk_count == 5

    # 1) 精确报警码 + 无权限限制时，两篇含 ALM-304 均召回；限制 L1+WS-01 后只剩公开切片
    hits_pub = index.search_sync(
        "ALM-304",
        top_k=5,
        metadata_filter=MetadataFilter(max_clearance_rank=1, allowed_workshops=["WS-01"]),
    )
    assert [h.chunk_id for h in hits_pub] == [c1.chunk_id]

    # 2) 零词面交集 -> 必须返回空列表而非噪声
    assert index.search_sync("完全不存在的外星名词XYZ") == []

    # 3) 按 doc_id 改短更新 -> 彻底清除旧切片 c2（消灭幽灵切片）
    c1_new = _make_child("c1_new", "修订版：ALM-304 需先做氦质谱检漏。", doc_id="d_pub")
    index.upsert_children("d_pub", [c1_new])
    assert index.chunk_count == 4
    assert index.search_sync("SC-108") == []
    hits_after = index.search_sync("氦质谱检漏")
    assert [h.chunk_id for h in hits_after] == [c1_new.chunk_id]


def test_reciprocal_rank_fusion_synergy_dedup_weights_and_validation() -> None:
    # 双路共振验证：c_both 在两路都排第 2，应反超仅在单路排第 1 的 c_dense1 / c_bm25_1
    dense = [
        _make_retrieved("c_dense1", 0.95),
        _make_retrieved("c_both", 0.88),
        _make_retrieved("c_both", 0.80),  # 同路重复，必须去重不重复加分
    ]
    bm25 = [
        _make_retrieved("c_bm25_1", 12.5),
        _make_retrieved("c_both", 9.8),
    ]
    fused = reciprocal_rank_fusion({"dense": dense, "bm25": bm25}, k=60, top_k=3)

    assert fused[0].child.chunk_id == "c_both"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 2
    assert fused[0].matched_channels == ["dense", "bm25"]
    expected_both = 1.0 / 62 + 1.0 / 62
    assert fused[0].rrf_score == pytest.approx(expected_both)
    assert fused[0].child.score == pytest.approx(expected_both)

    # 权重倾斜验证：
    # k=60 时，1/61 与 1/62 差距极小，即使 0.5 vs 3.0 仍由双路共振胜出；
    # 改用 k=2（Qdrant 默认 RRF 平滑值）+ 偏重 BM25 后，BM25 第 1 名即可反超！
    fused_k60_mild = reciprocal_rank_fusion(
        {"dense": dense, "bm25": bm25},
        k=60,
        weights={"dense": 0.5, "bm25": 3.0},
        top_k=3,
    )
    assert fused_k60_mild[0].child.chunk_id == "c_both"

    fused_weighted = reciprocal_rank_fusion(
        {"dense": dense, "bm25": bm25},
        k=2,
        weights={"dense": 0.5, "bm25": 3.0},
        top_k=3,
    )
    assert fused_weighted[0].child.chunk_id == "c_bm25_1"

    # Tie-breaker 确定性验证：分值完全相同时按 matched_channels、min_rank、chunk_id 排序
    tie = reciprocal_rank_fusion(
        {"dense": [_make_retrieved("b_id", 0.9)], "bm25": [_make_retrieved("a_id", 5.0)]},
        k=60,
        top_k=2,
    )
    assert [t.child.chunk_id for t in tie] == ["a_id", "b_id"]

    # 非法参数校验
    with pytest.raises(ValueError, match="k 必须大于 0"):
        reciprocal_rank_fusion({"dense": dense}, k=0)
    with pytest.raises(ValueError, match="top_k 必须大于 0"):
        reciprocal_rank_fusion({"dense": dense}, top_k=0)
    with pytest.raises(ValueError, match="权重必须大于 0"):
        reciprocal_rank_fusion({"dense": dense}, weights={"dense": 0.0})


async def test_hybrid_rag_pipeline_and_empty_refusal(tmp_path: Path) -> None:
    doc = load_mineru_json(FIXTURE_PATH)
    meta = DocAccessMeta(
        doc_id="sms_api_v1",
        source_file="sms_api.pdf",
        clearance_level="L1_PUBLIC",
        workshop_scope="ALL",
    )
    chunk_res = ParentChildChunker(
        parent_max_tokens=1200,
        child_max_tokens=240,
        child_overlap_tokens=30,
    ).chunk_loaded_doc(doc, meta)

    client = AsyncQdrantClient(location=":memory:")
    try:
        vstore = QdrantVectorStore(client, "day17_fixture_hybrid")
        pstore = SQLiteParentStore(tmp_path / "parents.sqlite3")
        embedder = HashEmbeddingClient(dimension=256)
        await ingest_chunking_result(
            chunk_res,
            embedder=embedder,
            vector_store=vstore,
            parent_store=pstore,
        )

        bm25 = BM25Index()
        bm25.add_children(chunk_res.children)
        hybrid = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)

        llm_calls = 0

        async def fake_llm(messages: list[dict[str, str]]) -> str:
            nonlocal llm_calls
            llm_calls += 1
            return "状态码 117 表示 IP 地址认证错 [来源: sms_api.pdf#P6-P7]。"

        rag = NativeRAGPipeline(
            embedder=embedder,
            vector_store=vstore,
            parent_store=pstore,
            hybrid_retriever=hybrid,
            llm_caller=fake_llm,
        )

        # 真实 21 页 PDF 样本：精确查错误码 117 / 116
        ans = await rag.answer("117 116", top_k=5, score_threshold=0.05)
        assert ans.used_fallback_refusal is False
        assert any(c.label == "sms_api.pdf#P6-P7" for c in ans.citations)
        assert llm_calls == 1

        # 无关提问（设较高 dense_score_threshold 且 BM25 零命中）-> 确定性拒答，零 LLM 调用
        empty_ans = await rag.answer("完全不存在的火星拉晶口令XYZ999", score_threshold=0.95)
        assert empty_ans.used_fallback_refusal is True
        assert empty_ans.answer == REFUSAL_MESSAGE
        assert llm_calls == 1
    finally:
        await client.close()


async def test_qdrant_native_hybrid_store_with_filter() -> None:
    client = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantNativeHybridStore(client, "day17_native_hybrid")
        assert await store.ensure_collection(vector_size=4) is True
        assert await store.ensure_collection(vector_size=4) is False

        c_pub = _make_child(
            "pub_304",
            "ALM-304 副室真空泄漏排查步骤",
            doc_id="d1",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
            workshop_scope="WS-01",
        )
        c_sec = _make_child(
            "sec_304",
            "ALM-304 核心配方参数调整表",
            doc_id="d2",
            clearance_level="L3_PROCESS_SECRET",
            clearance_rank=3,
            workshop_scope="WS-01",
        )
        c_other = _make_child(
            "other_108",
            "一般炉体日常清洁记录",
            doc_id="d3",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
            workshop_scope="WS-01",
        )
        await store.upsert_children(
            [c_pub, c_sec, c_other],
            [[0.9, 0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.85, 0.2, 0.0, 0.0]],
        )

        # 注入 L1 权限过滤：即使 c_sec 向量最相似，也绝不能越权返回
        l1_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="clearance_rank",
                    range=models.Range(lte=1),
                )
            ]
        )
        hits = await store.hybrid_search(
            "ALM-304 真空泄漏",
            [1.0, 0.0, 0.0, 0.0],
            top_k=3,
            query_filter=l1_filter,
        )
        assert len(hits) == 2
        assert hits[0].chunk_id == c_pub.chunk_id
        assert all(h.clearance_rank <= 1 for h in hits)
    finally:
        await client.close()


async def test_offline_benchmark_hybrid_beats_single_channels() -> None:
    report = await run_benchmark(ConceptSemanticEmbedder(), mode_label="test")
    # 诚实回归断言：离线可控实验下 Hybrid 的 Recall@3 严格超过双单路，
    # 且 Recall@1 与 MRR 显著超过纯向量（同时暴露 RRF 仍需 Day 18 Rerank 把 #2 推到 #1 的事实）
    assert report.hybrid_metrics.recall_at_3 > report.dense_metrics.recall_at_3
    assert report.hybrid_metrics.recall_at_3 > report.bm25_metrics.recall_at_3
    assert report.hybrid_metrics.recall_at_1 > report.dense_metrics.recall_at_1
    assert report.hybrid_metrics.mrr > report.dense_metrics.mrr
