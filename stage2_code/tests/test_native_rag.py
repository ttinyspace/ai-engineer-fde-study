from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from qdrant_client import AsyncQdrantClient

from solar_cz_ai.rag.chunker import ParentChildChunker
from solar_cz_ai.rag.embedder import HashEmbeddingClient, OpenAICompatibleEmbedder
from solar_cz_ai.rag.mineru_loader import load_mineru_json
from solar_cz_ai.rag.native_rag import (
    REFUSAL_MESSAGE,
    NativeRAGPipeline,
    assemble_parent_context,
)
from solar_cz_ai.rag.parent_store import SQLiteParentStore
from solar_cz_ai.rag.vector_store import (
    QdrantVectorStore,
    RetrievedChild,
    ingest_chunking_result,
)
from solar_cz_ai.schemas.rag_chunk import DocAccessMeta, ParentChunk

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sms_api_mineru_4_4_6.json"


def _make_embedding_response(items: list[tuple[int, list[float]]]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(index=idx, embedding=vec) for idx, vec in items])


async def test_embedder_batching_concurrency_and_index_reordering() -> None:
    in_flight = 0
    max_seen_in_flight = 0
    batch_sizes: list[int] = []

    async def fake_create(**kwargs: object) -> SimpleNamespace:
        nonlocal in_flight, max_seen_in_flight
        inputs = list(kwargs["input"])  # type: ignore[arg-type]
        batch_sizes.append(len(inputs))
        in_flight += 1
        max_seen_in_flight = max(max_seen_in_flight, in_flight)
        try:
            await asyncio.sleep(0.02)
            # 故意倒序返回 index，验证客户端会按 item.index 重排还原顺序
            items = [
                (idx, [float(int(text.split("_")[1])), float(idx), 0.0, 1.0])
                for idx, text in enumerate(inputs)
            ]
            items.reverse()
            return _make_embedding_response(items)
        finally:
            in_flight -= 1

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=fake_create))
    embedder = OpenAICompatibleEmbedder(
        fake_client,  # type: ignore[arg-type]
        model="mock-embed",
        dimension=4,
        batch_size=2,
        max_concurrency=2,
    )

    texts = [f"item_{i}" for i in range(5)]
    vectors = await embedder.embed_texts(texts)

    assert sorted(batch_sizes) == [1, 2, 2]
    assert max_seen_in_flight <= 2
    assert [int(v[0]) for v in vectors] == [0, 1, 2, 3, 4]

    with pytest.raises(ValueError, match="空白字符串"):
        await embedder.embed_texts(["有效文本", "   "])


async def test_embedder_retries_429_and_does_not_retry_400() -> None:
    req = httpx.Request("POST", "https://api.example.com/v1/embeddings")
    resp_429 = httpx.Response(429, request=req)
    resp_400 = httpx.Response(400, request=req)

    # 场景 1：前两次 429 限流，第 3 次成功
    create_429 = AsyncMock(
        side_effect=[
            openai.RateLimitError("rate limit", response=resp_429, body=None),
            openai.RateLimitError("rate limit", response=resp_429, body=None),
            _make_embedding_response([(0, [0.1, 0.2, 0.3, 0.4])]),
        ]
    )
    embedder_retry = OpenAICompatibleEmbedder(
        SimpleNamespace(embeddings=SimpleNamespace(create=create_429)),  # type: ignore[arg-type]
        model="mock-embed",
        dimension=4,
    )
    vecs = await embedder_retry.embed_texts(["复投功率上限"])
    assert len(vecs) == 1
    assert create_429.await_count == 3

    # 场景 2：400 参数错误属于不可重试异常，必须立即失败且只调 1 次
    create_400 = AsyncMock(
        side_effect=openai.BadRequestError("invalid input", response=resp_400, body=None)
    )
    embedder_bad = OpenAICompatibleEmbedder(
        SimpleNamespace(embeddings=SimpleNamespace(create=create_400)),  # type: ignore[arg-type]
        model="mock-embed",
        dimension=4,
    )
    with pytest.raises(openai.BadRequestError):
        await embedder_bad.embed_texts(["bad input"])
    assert create_400.await_count == 1


async def test_ingest_hash_skip_and_ghost_chunk_cleanup(tmp_path: Path) -> None:
    client = AsyncQdrantClient(location=":memory:")
    try:
        vector_store = QdrantVectorStore(client, "test_idem")
        parent_store = SQLiteParentStore(tmp_path / "parents.sqlite3")
        base_embedder = HashEmbeddingClient(dimension=64)

        embed_calls = 0
        fail_next = False

        class CountingEmbedder:
            dimension = 64

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                nonlocal embed_calls
                embed_calls += 1
                if fail_next:
                    raise RuntimeError("模拟上游 Embedding API 故障")
                return await base_embedder.embed_texts(texts)

        embedder = CountingEmbedder()
        chunker = ParentChildChunker(parent_max_tokens=500, child_max_tokens=120)
        meta = DocAccessMeta(doc_id="sop_v1", source_file="sop.md", clearance_level="L1_PUBLIC")

        md_v1 = (
            "# 1 工艺\n复投阶段功率上限 98.5 kW。\n\n"
            "# 2 吹扫\n副室真空度高于 20Pa 立即暂停拉速并氩气吹扫。\n\n"
            "# 3 停炉\n连续断线三次须通知工艺工程师排查热场。"
        )
        res_v1 = chunker.chunk_markdown(md_v1, meta)
        assert len(res_v1.children) == 3

        # 1) 首次入库
        r1 = await ingest_chunking_result(
            res_v1, embedder=embedder, vector_store=vector_store, parent_store=parent_store
        )
        assert r1.status == "ingested"
        assert not r1.deleted_old_version
        assert embed_calls == 1
        assert await vector_store.count_points("sop_v1") == 3

        # 2) 内容完全未变 -> 哈希命中直接跳过，0 次 Embedding 调用
        r2 = await ingest_chunking_result(
            res_v1, embedder=embedder, vector_store=vector_store, parent_store=parent_store
        )
        assert r2.status == "skipped"
        assert embed_calls == 1

        # 3) 文档改短为 1 个子块，但先模拟 Embedding 失败 -> 旧版本 3 条必须完好保留
        res_v2 = chunker.chunk_markdown("# 1 工艺\n修订后仅保留复投功率上限 95 kW。", meta)
        assert len(res_v2.children) == 1
        fail_next = True
        with pytest.raises(RuntimeError, match="模拟上游 Embedding API 故障"):
            await ingest_chunking_result(
                res_v2, embedder=embedder, vector_store=vector_store, parent_store=parent_store
            )
        assert await vector_store.count_points("sop_v1") == 3

        # 4) 恢复正常重灌改短版本 -> 删除旧 3 条幽灵切片，只剩 1 条新切片
        fail_next = False
        r3 = await ingest_chunking_result(
            res_v2, embedder=embedder, vector_store=vector_store, parent_store=parent_store
        )
        assert r3.status == "updated"
        assert r3.deleted_old_version is True
        assert await vector_store.count_points("sop_v1") == 1
    finally:
        await client.close()


def test_parent_dedup_ordering_and_token_budget() -> None:
    p1 = ParentChunk(
        parent_id="p1",
        doc_id="d1",
        source_file="sms_api.pdf",
        parent_index=0,
        section_path="1.3.3 响应状态值",
        block_type="table",
        page_span=(6, 7),
        raw_text="完整状态值表内容。" * 8,
        token_count=40,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )
    p2 = ParentChunk(
        parent_id="p2",
        doc_id="d1",
        source_file="sop.pdf",
        parent_index=1,
        section_path="2.1 吹扫",
        block_type="section_group",
        page_span=(3, 3),
        raw_text="氩气吹扫说明。" * 30,
        token_count=150,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )
    p3 = ParentChunk(
        parent_id="p3",
        doc_id="d1",
        source_file="other.pdf",
        parent_index=2,
        section_path="3.1 其他",
        block_type="section_group",
        page_span=(9, 9),
        raw_text="低分长背景文本。" * 40,
        token_count=200,
        department="process_dept",
        clearance_level="L1_PUBLIC",
        clearance_rank=1,
        workshop_scope="ALL",
    )

    def _hit(cid: str, pid: str, src: str, pg: int, pe: int | None, score: float) -> RetrievedChild:
        return RetrievedChild(
            chunk_id=cid,
            parent_id=pid,
            doc_id="d1",
            source_file=src,
            page_no=pg,
            page_end=pe,
            raw_text=f"snippet-{cid}",
            score=score,
            department="process_dept",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
            workshop_scope="ALL",
        )

    hits = [
        _hit("c1", "p1", "sms_api.pdf", 6, 7, 0.92),
        _hit("c2", "p2", "sop.pdf", 3, None, 0.85),
        _hit("c3", "p1", "sms_api.pdf", 7, 7, 0.81),  # 与 c1 同父块，必须去重
        _hit("c4", "p3", "other.pdf", 9, None, 0.60),  # 低分且超预算，必须裁剪
    ]
    ctx = assemble_parent_context(
        hits,
        {"p1": p1, "p2": p2, "p3": p3},
        # p1(约90 tok) + p2(约248 tok) 约 338 tok，p3(约280 tok) 超预算被裁剪
        max_context_tokens=400,
    )

    assert len(ctx.citations) == 2
    assert ctx.citations[0].label == "sms_api.pdf#P6-P7"
    assert ctx.citations[1].label == "sop.pdf#P3"
    assert ctx.dropped_parents == 1
    assert 'source="sms_api.pdf#P6-P7"' in ctx.context_xml
    assert "other.pdf" not in ctx.context_xml


async def test_empty_retrieval_returns_refusal_without_llm_call(tmp_path: Path) -> None:
    client = AsyncQdrantClient(location=":memory:")
    try:
        vector_store = QdrantVectorStore(client, "test_empty")
        parent_store = SQLiteParentStore(tmp_path / "parents.sqlite3")
        embedder = HashEmbeddingClient(dimension=64)
        await parent_store.init_schema()
        await vector_store.ensure_collection(vector_size=64)

        llm_mock = AsyncMock(return_value="不应该被调用")
        rag = NativeRAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            parent_store=parent_store,
            llm_caller=llm_mock,
        )
        ans = await rag.answer("不存在的冷门工艺参数", score_threshold=0.5)

        assert ans.used_fallback_refusal is True
        assert ans.answer == REFUSAL_MESSAGE
        assert ans.citations == []
        assert llm_mock.await_count == 0
    finally:
        await client.close()


async def test_end_to_end_mineru_21_page_fixture_rag_pipeline(tmp_path: Path) -> None:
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
        vector_store = QdrantVectorStore(client, "solar_cz_fixture_test")
        parent_store = SQLiteParentStore(tmp_path / "fixture_parents.sqlite3")
        embedder = HashEmbeddingClient(dimension=256)

        report = await ingest_chunking_result(
            chunk_res,
            embedder=embedder,
            vector_store=vector_store,
            parent_store=parent_store,
        )
        assert report.status == "ingested"
        assert report.children_count == len(chunk_res.children)
        assert await vector_store.count_points("sms_api_v1") == len(chunk_res.children)

        captured_messages: list[list[dict[str, str]]] = []

        async def fake_llm(messages: list[dict[str, str]]) -> str:
            captured_messages.append(messages)
            return "状态码 0 表示提交成功，具体含义见响应状态值说明表 [来源: sms_api.pdf#P6-P7]。"

        rag = NativeRAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            parent_store=parent_store,
            llm_caller=fake_llm,
        )
        ans = await rag.answer(
            "117 IP地址认证错 116 签名不合法 1.3.3响应状态值说明",
            top_k=6,
            score_threshold=0.1,
            max_context_tokens=3500,
        )

        assert ans.used_fallback_refusal is False
        assert ans.retrieved_child_count > 0
        assert ans.used_parent_count <= ans.retrieved_child_count
        assert any(c.label == "sms_api.pdf#P6-P7" for c in ans.citations)
        assert "[来源: sms_api.pdf#P6-P7]" in ans.answer
        assert len(captured_messages) == 1
        user_prompt = captured_messages[0][1]["content"]
        assert '<evidence id="' in user_prompt
        assert 'source="sms_api.pdf#P6-P7"' in user_prompt
    finally:
        await client.close()


async def test_local_disk_qdrant_persistence(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant_local"
    parent_db = tmp_path / "parents.sqlite3"
    embedder = HashEmbeddingClient(dimension=64)
    meta = DocAccessMeta(doc_id="persist_doc", source_file="persist.md")
    chunk_res = ParentChildChunker().chunk_markdown(
        "# 1.1 热场维护\n拉晶完毕降温至 300 ℃ 以下方可开启主室炉门。",
        meta,
    )

    # 第一轮连接：落盘写入并关闭
    c1 = AsyncQdrantClient(path=str(qdrant_dir))
    try:
        await ingest_chunking_result(
            chunk_res,
            embedder=embedder,
            vector_store=QdrantVectorStore(c1, "persist_col"),
            parent_store=SQLiteParentStore(parent_db),
        )
    finally:
        await c1.close()

    # 第二轮全新连接：模拟进程重启后仍能直接检索并回表
    c2 = AsyncQdrantClient(path=str(qdrant_dir))
    try:
        vs2 = QdrantVectorStore(c2, "persist_col")
        ps2 = SQLiteParentStore(parent_db)
        assert await vs2.count_points("persist_doc") == 1
        q_vec = (await embedder.embed_texts(["降温至 300 ℃ 开启炉门"]))[0]
        hits = await vs2.search_children(q_vec, top_k=3)
        assert len(hits) == 1
        parents = await ps2.get_parents_by_ids([hits[0].parent_id])
        assert "300 ℃ 以下" in parents[hits[0].parent_id].raw_text
    finally:
        await c2.close()
