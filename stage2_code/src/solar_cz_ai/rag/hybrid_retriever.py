"""倒数排名融合（RRF）、双路混合检索编排与 Qdrant 原生双向量混合检索对照实现。"""

from __future__ import annotations

import asyncio
import zlib
from collections import Counter

from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models

from solar_cz_ai.rag.bm25_retriever import BM25Index, MetadataFilter, SolarTokenizer
from solar_cz_ai.rag.embedder import EmbeddingClient
from solar_cz_ai.rag.vector_store import QdrantVectorStore, RetrievedChild
from solar_cz_ai.schemas.rag_chunk import ChildChunk


class FusedChild(BaseModel):
    """RRF 融合后的单条候选切片，完整保留两路名次与原始得分以便调试和评测。"""

    child: RetrievedChild
    rrf_score: float = Field(ge=0.0)
    dense_rank: int | None = Field(default=None, ge=1)
    sparse_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    sparse_score: float | None = None
    matched_channels: list[str] = Field(default_factory=list)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChild]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 6,
) -> list[FusedChild]:
    """手写标准 1-based 倒数排名融合（RRF）。

    公式：RRF(d) = sum( weight_r / (k + rank_r(d)) )
    核心保护：
    1. 同一检索路内按 `chunk_id` 去重，仅计入首次出现的最高名次；
    2. 确定性 Tie-breaker：`(-rrf_score, -len(matched_channels), min_rank, chunk_id)`；
    3. 输出 `child.score` 更新为 `rrf_score`，可无缝传入 Day 16 的 `assemble_parent_context()`。
    """
    if k <= 0:
        raise ValueError("RRF 平滑常数 k 必须大于 0")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    effective_weights = weights or {}
    for ch_name in ranked_lists:
        w = effective_weights.get(ch_name, 1.0)
        if w <= 0.0:
            raise ValueError(f"通道 {ch_name!r} 的权重必须大于 0，当前为 {w}")

    # 聚合字典：chunk_id -> 累积信息
    agg: dict[str, dict[str, object]] = {}

    for channel, items in ranked_lists.items():
        weight = effective_weights.get(channel, 1.0)
        seen_in_channel: set[str] = set()
        rank = 0
        for item in items:
            if item.chunk_id in seen_in_channel:
                continue
            seen_in_channel.add(item.chunk_id)
            rank += 1

            contribution = weight / (k + rank)
            entry = agg.get(item.chunk_id)
            if entry is None:
                entry = {
                    "child": item,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                    "matched_channels": [],
                    "min_rank": rank,
                }
                agg[item.chunk_id] = entry

            entry["rrf_score"] = float(entry["rrf_score"]) + contribution  # type: ignore[arg-type]
            entry["min_rank"] = min(int(entry["min_rank"]), rank)  # type: ignore[arg-type]
            channels: list[str] = entry["matched_channels"]  # type: ignore[assignment]
            channels.append(channel)

            if channel == "dense":
                entry["dense_rank"] = rank
                entry["dense_score"] = item.score
            elif channel in ("bm25", "sparse"):
                entry["sparse_rank"] = rank
                entry["sparse_score"] = item.score

    sorted_entries = sorted(
        agg.items(),
        key=lambda kv: (
            -float(kv[1]["rrf_score"]),  # type: ignore[arg-type]
            -len(kv[1]["matched_channels"]),  # type: ignore[arg-type]
            int(kv[1]["min_rank"]),  # type: ignore[arg-type]
            kv[0],
        ),
    )

    fused: list[FusedChild] = []
    for _cid, entry in sorted_entries[:top_k]:
        base_child: RetrievedChild = entry["child"]  # type: ignore[assignment]
        rrf_score = float(entry["rrf_score"])  # type: ignore[arg-type]
        fused.append(
            FusedChild(
                child=base_child.model_copy(update={"score": rrf_score}),
                rrf_score=rrf_score,
                dense_rank=entry["dense_rank"],  # type: ignore[arg-type]
                sparse_rank=entry["sparse_rank"],  # type: ignore[arg-type]
                dense_score=entry["dense_score"],  # type: ignore[arg-type]
                sparse_score=entry["sparse_score"],  # type: ignore[arg-type]
                matched_channels=list(entry["matched_channels"]),  # type: ignore[arg-type]
            )
        )
    return fused


def to_retrieved_children(fused: list[FusedChild]) -> list[RetrievedChild]:
    """将融合结果提取为 Day 16 `assemble_parent_context` 可直接消费的切片列表。"""
    return [item.child for item in fused]


class HybridRetriever:
    """并行的 Qdrant 向量检索 + 本地 BM25 稀疏检索 + 手写 RRF 融合器。"""

    def __init__(
        self,
        *,
        embedder: EmbeddingClient,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index

    async def retrieve(
        self,
        question: str,
        *,
        top_k: int = 6,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        dense_score_threshold: float | None = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        qdrant_filter: models.Filter | None = None,
        bm25_filter: MetadataFilter | None = None,
    ) -> list[FusedChild]:
        """并行召回 Dense + BM25 两路候选，再用 RRF 合并排名。"""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("提问内容不能为空")

        query_vec = (await self._embedder.embed_texts([cleaned_q]))[0]
        dense_hits, bm25_hits = await asyncio.gather(
            self._vector_store.search_children(
                query_vec,
                top_k=dense_top_k,
                score_threshold=dense_score_threshold,
                query_filter=qdrant_filter,
            ),
            self._bm25_index.search(
                cleaned_q,
                top_k=sparse_top_k,
                metadata_filter=bm25_filter,
            ),
        )
        return reciprocal_rank_fusion(
            {"dense": dense_hits, "bm25": bm25_hits},
            k=rrf_k,
            weights={"dense": dense_weight, "bm25": sparse_weight},
            top_k=top_k,
        )


class TermHashSparseEncoder:
    """将分词结果转为 Qdrant `SparseVector`（TF 由客户端统计，IDF 交给服务端计算）。

    说明：用无符号 32 位确定性 `crc32` 将词元映射为整数维度索引，无需维护跨进程词表；
    生产中如使用 `bge-m3` / `SPLADE`，只需把该编码器替换为模型输出的稀疏权重字典即可。
    """

    def __init__(self, tokenizer: SolarTokenizer | None = None) -> None:
        self._tokenizer = tokenizer or SolarTokenizer()

    def encode(self, text: str, *, for_search: bool = False) -> models.SparseVector:
        tokens = self._tokenizer.tokenize(text, for_search=for_search)
        if not tokens:
            return models.SparseVector(indices=[], values=[])
        counts: Counter[int] = Counter()
        for tok in tokens:
            idx = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
            counts[idx] += 1
        sorted_items = sorted(counts.items())
        return models.SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[float(tf) for _, tf in sorted_items],
        )


class QdrantNativeHybridStore:
    """基于 qdrant-client 1.20.1 原生双向量 + Prefetch + RrfQuery 的单库混合检索方案。

    适用场景：生产多副本部署，希望把 Dense、Sparse、Payload 权限过滤与 RRF 融合
    全部收敛到 Qdrant 单一服务内，避免多副本应用内存各维护一份 BM25 索引。
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection_name: str,
        *,
        sparse_encoder: TermHashSparseEncoder | None = None,
    ) -> None:
        self._client = client
        self.collection_name = collection_name
        self._sparse_encoder = sparse_encoder or TermHashSparseEncoder()

    async def ensure_collection(self, vector_size: int) -> bool:
        """创建同时支持命名密集向量与 IDF 稀疏向量的 Collection。"""
        if await self._client.collection_exists(self.collection_name):
            return False

        await self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                # Qdrant 服务端自动按全库统计 DF 并应用 IDF 加权
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        return True

    async def upsert_children(
        self,
        children: list[ChildChunk],
        dense_vectors: list[list[float]],
    ) -> None:
        if len(children) != len(dense_vectors):
            raise ValueError("子块与密集向量数量不一致")
        if not children:
            return

        points = [
            models.PointStruct(
                id=child.chunk_id,
                vector={
                    "dense": d_vec,
                    "sparse": self._sparse_encoder.encode(child.embedding_text, for_search=True),
                },
                payload={
                    "parent_id": child.parent_id,
                    "doc_id": child.doc_id,
                    "source_file": child.source_file,
                    "section_path": child.section_path,
                    "block_type": child.block_type,
                    "page_no": child.page_no,
                    "page_end": child.page_end,
                    "bbox": child.bbox,
                    "raw_text": child.raw_text,
                    "department": child.department,
                    "clearance_level": child.clearance_level,
                    "clearance_rank": child.clearance_rank,
                    "workshop_scope": child.workshop_scope,
                },
            )
            for child, d_vec in zip(children, dense_vectors, strict=True)
        ]
        await self._client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    async def hybrid_search(
        self,
        query_text: str,
        query_dense_vector: list[float],
        *,
        top_k: int = 6,
        prefetch_limit: int = 20,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        query_filter: models.Filter | None = None,
    ) -> list[RetrievedChild]:
        """单次 RPC 完成双路 Prefetch + 统一 Payload 过滤 + 服务端 RRF 融合。

        注意：qdrant-client 1.20.1 中 `FusionQuery(fusion=Fusion.RRF)` 默认 k=2，
        若需显式指定 k=60 与通道权重，应使用 `RrfQuery(rrf=Rrf(k=..., weights=...))`。
        """
        sparse_query = self._sparse_encoder.encode(query_text, for_search=False)
        prefetch = [
            models.Prefetch(
                query=query_dense_vector,
                using="dense",
                limit=prefetch_limit,
                filter=query_filter,
            ),
            models.Prefetch(
                query=sparse_query,
                using="sparse",
                limit=prefetch_limit,
                filter=query_filter,
            ),
        ]
        response = await self._client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.RrfQuery(
                rrf=models.Rrf(k=rrf_k, weights=[dense_weight, sparse_weight])
            ),
            limit=top_k,
            with_payload=True,
        )
        results: list[RetrievedChild] = []
        for pt in response.points:
            payload = pt.payload or {}
            results.append(
                RetrievedChild(
                    chunk_id=str(pt.id),
                    parent_id=str(payload["parent_id"]),
                    doc_id=str(payload["doc_id"]),
                    source_file=str(payload["source_file"]),
                    section_path=str(payload.get("section_path", "")),
                    block_type=payload.get("block_type", "text"),
                    page_no=int(payload["page_no"]),
                    page_end=(
                        int(payload["page_end"]) if payload.get("page_end") is not None else None
                    ),
                    bbox=list(payload.get("bbox", [])),
                    raw_text=str(payload["raw_text"]),
                    score=float(pt.score),
                    department=str(payload["department"]),
                    clearance_level=payload["clearance_level"],
                    clearance_rank=int(payload["clearance_rank"]),
                    workshop_scope=payload["workshop_scope"],
                )
            )
        return results
