"""Qdrant 异步向量库封装与文档级哈希幂等增量入库编排。

注意：适配 qdrant-client 1.20.1（该版本已彻底移除 search()，统一使用 query_points()）。
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Literal

from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models

from solar_cz_ai.rag.embedder import EmbeddingClient
from solar_cz_ai.rag.parent_store import ParentStore
from solar_cz_ai.schemas.rag_chunk import (
    ChildChunk,
    ChunkingResult,
    ClearanceLevel,
    WorkshopScope,
)

logger = logging.getLogger(__name__)


class RetrievedChild(BaseModel):
    """Qdrant 召回的单条子切片结果（含相似度分数、来源坐标与权限字段）。"""

    chunk_id: str
    parent_id: str
    doc_id: str
    source_file: str
    section_path: str = ""
    block_type: Literal["text", "table", "code"] = "text"
    page_no: int = Field(ge=1)
    page_end: int | None = None
    bbox: list[float] = Field(default_factory=list)
    raw_text: str
    score: float
    department: str
    clearance_level: ClearanceLevel
    clearance_rank: int = Field(ge=1, le=4)
    workshop_scope: WorkshopScope


class IngestReport(BaseModel):
    """文档增量入库执行回执。"""

    doc_id: str
    status: Literal["ingested", "updated", "skipped"]
    content_hash: str
    parents_count: int = Field(ge=0)
    children_count: int = Field(ge=0)
    deleted_old_version: bool = False


def compute_chunking_hash(result: ChunkingResult) -> str:
    """对切分结果的文本、页码与权限标签计算确定性 SHA-256 指纹。

    只要任意正文、页码坐标或密级/车间权限发生变更，指纹即变化并触发增量更新；
    完全未变时则跳过 Embedding 与写入，省去无谓的 API 费用。
    """
    payload = [
        {
            "section_path": c.section_path,
            "block_type": c.block_type,
            "page_no": c.page_no,
            "page_end": c.page_end,
            "embedding_text": c.embedding_text,
            "clearance_level": c.clearance_level,
            "workshop_scope": c.workshop_scope,
        }
        for c in result.children
    ]
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class QdrantVectorStore:
    """围绕 AsyncQdrantClient 的轻量生产封装（只放子块向量 + 轻量元数据 Payload）。"""

    def __init__(self, client: AsyncQdrantClient, collection_name: str) -> None:
        self._client = client
        self.collection_name = collection_name

    async def ensure_collection(
        self,
        vector_size: int,
        *,
        m: int = 16,
        ef_construct: int = 100,
    ) -> bool:
        """幂等建表与建 Payload 索引；已存在则直接返回 False，绝不误删线上数据。"""
        if await self._client.collection_exists(self.collection_name):
            return False

        await self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=m,
                ef_construct=ef_construct,
            ),
        )
        # 提前为 doc_id 删旧切片以及 Day 19 RBAC 权限预过滤建好 Payload 索引
        # 注：本地内存/磁盘模式会打印 UserWarning 提示仅 Server 模式生效，但调用安全返回 COMPLETED
        index_specs = (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("clearance_rank", models.PayloadSchemaType.INTEGER),
            ("workshop_scope", models.PayloadSchemaType.KEYWORD),
        )
        for field_name, field_schema in index_specs:
            await self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )
        return True

    async def delete_by_doc_id(self, doc_id: str) -> None:
        """按 doc_id 彻底删除旧版本全部子块点，防止文档改短后残留幽灵脏切片。"""
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            )
        )
        await self._client.delete(
            collection_name=self.collection_name,
            points_selector=selector,
            wait=True,
        )

    async def upsert_children(
        self,
        children: list[ChildChunk],
        vectors: list[list[float]],
        *,
        batch_size: int = 100,
    ) -> None:
        """分批幂等写入子块向量与 Payload（不重复存带检索头的 embedding_text，节省内存）。"""
        if len(children) != len(vectors):
            raise ValueError(
                f"子块与向量数量不一致：children={len(children)}，vectors={len(vectors)}"
            )
        if not children:
            return

        points = [
            models.PointStruct(
                id=child.chunk_id,
                vector=vec,
                payload={
                    "parent_id": child.parent_id,
                    "doc_id": child.doc_id,
                    "source_file": child.source_file,
                    "chunk_index": child.chunk_index,
                    "section_path": child.section_path,
                    "block_type": child.block_type,
                    "page_no": child.page_no,
                    "page_end": child.page_end,
                    "bbox": child.bbox,
                    "raw_text": child.raw_text,
                    "token_count": child.token_count,
                    "department": child.department,
                    "clearance_level": child.clearance_level,
                    "clearance_rank": child.clearance_rank,
                    "workshop_scope": child.workshop_scope,
                },
            )
            for child, vec in zip(children, vectors, strict=True)
        ]

        for i in range(0, len(points), batch_size):
            await self._client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

    async def search_children(
        self,
        query_vector: list[float],
        *,
        top_k: int = 6,
        score_threshold: float | None = None,
        query_filter: models.Filter | None = None,
    ) -> list[RetrievedChild]:
        """使用 qdrant-client 1.20.x 统一接口 query_points 执行余弦相似度检索。"""
        response = await self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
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

    async def count_points(self, doc_id: str | None = None) -> int:
        """精确统计集合或指定文档的点位数量，便于入库核对与单测断言。"""
        count_filter = None
        if doc_id is not None:
            count_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            )
        res = await self._client.count(
            collection_name=self.collection_name,
            count_filter=count_filter,
            exact=True,
        )
        return int(res.count)


async def ingest_chunking_result(
    result: ChunkingResult,
    *,
    embedder: EmbeddingClient,
    vector_store: QdrantVectorStore,
    parent_store: ParentStore,
    force: bool = False,
) -> IngestReport:
    """安全幂等增量入库流水线：

    1. 计算切分结果指纹并与台账比对，未变更且非 force 时直接跳过（0 Embedding 成本）；
    2. 先调用 Embedding API 算完全部新向量（失败则直接抛错，绝不提前删旧数据导致知识库变空）；
    3. 新向量就绪后，如存在旧版本则先按 doc_id 删除旧点（消灭文档改短残留的幽灵切片）；
    4. 写入 Qdrant 子块向量与 SQLite 父块全文及新哈希台账。
    """
    await parent_store.init_schema()
    await vector_store.ensure_collection(vector_size=embedder.dimension)

    content_hash = compute_chunking_hash(result)
    old_hash = await parent_store.get_doc_hash(result.doc_id)

    if not force and old_hash == content_hash:
        return IngestReport(
            doc_id=result.doc_id,
            status="skipped",
            content_hash=content_hash,
            parents_count=len(result.parents),
            children_count=len(result.children),
            deleted_old_version=False,
        )

    # 关键容错顺序：必须先算出新向量，成功后才允许清理旧版本数据
    texts = [child.embedding_text for child in result.children]
    vectors = await embedder.embed_texts(texts)

    deleted_old = False
    if old_hash is not None:
        await vector_store.delete_by_doc_id(result.doc_id)
        deleted_old = True

    await vector_store.upsert_children(result.children, vectors)

    source_file = (
        result.parents[0].source_file
        if result.parents
        else (result.children[0].source_file if result.children else result.doc_id)
    )
    await parent_store.replace_document(
        doc_id=result.doc_id,
        source_file=source_file,
        content_hash=content_hash,
        parents=result.parents,
        child_count=len(result.children),
    )

    return IngestReport(
        doc_id=result.doc_id,
        status="updated" if deleted_old else "ingested",
        content_hash=content_hash,
        parents_count=len(result.parents),
        children_count=len(result.children),
        deleted_old_version=deleted_old,
    )
