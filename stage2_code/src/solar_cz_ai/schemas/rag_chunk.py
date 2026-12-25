from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ClearanceLevel = Literal[
    "L1_PUBLIC",
    "L2_QUALITY_EQUIP",
    "L3_PROCESS_SECRET",
    "L4_COST_FINANCE",
]
WorkshopScope = Literal["WS-01", "WS-02", "ALL"]

# 将密级字符串映射为 1..4 整数，方便 Qdrant 检索时直接用 clearance_rank <= N 做范围预过滤
CLEARANCE_RANK_MAP: dict[str, int] = {
    "L1_PUBLIC": 1,
    "L2_QUALITY_EQUIP": 2,
    "L3_PROCESS_SECRET": 3,
    "L4_COST_FINANCE": 4,
}


def make_deterministic_uuid(key: str) -> str:
    """生成确定性 UUID5，同时满足 Qdrant Point ID 格式校验与重复灌库幂等 upsert。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"solar-cz:{key}"))


class DocAccessMeta(BaseModel):
    """文档入库时的企业级权限与来源元数据契约。"""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    department: str = "process_dept"
    clearance_level: ClearanceLevel = "L1_PUBLIC"
    workshop_scope: WorkshopScope = "ALL"

    @property
    def clearance_rank(self) -> int:
        return CLEARANCE_RANK_MAP[self.clearance_level]


class ParentChunk(BaseModel):
    """父文档块：保留完整章节或整张表上下文喂给 LLM，不计算向量。"""

    parent_id: str
    doc_id: str
    source_file: str
    parent_index: int = Field(ge=0)
    section_path: str = ""
    block_type: Literal["section_group", "table"] = "section_group"
    page_span: tuple[int, int]  # 覆盖的起止物理页码 (start_page, end_page)
    raw_text: str  # 完整原文章节或完整表格文本
    token_count: int = Field(ge=0)
    department: str
    clearance_level: ClearanceLevel
    clearance_rank: int = Field(ge=1, le=4)
    workshop_scope: WorkshopScope


class ChildChunk(BaseModel):
    """子文档块：用于算向量进 Qdrant，冗余下沉权限字段支持单次零 Join 预过滤。"""

    chunk_id: str
    parent_id: str
    doc_id: str
    source_file: str
    chunk_index: int = Field(ge=0)
    section_path: str = ""
    block_type: Literal["text", "table", "code"] = "text"
    page_no: int = Field(ge=1)  # 起始物理页码（前端 PDF 跳转基准）
    page_end: int | None = None  # 若来自 Day 14 跨页缝合块，保留结束页码供高亮范围使用
    bbox: list[float] = Field(default_factory=list)
    raw_text: str  # 干净原文，供前端高亮匹配与人工核对（不含检索头）
    embedding_text: str  # 前置拼接 [文档 | 章节] 上下文头的文本，专用于算向量防指代不明
    token_count: int = Field(ge=0)
    department: str
    clearance_level: ClearanceLevel
    clearance_rank: int = Field(ge=1, le=4)
    workshop_scope: WorkshopScope


class ChunkingResult(BaseModel):
    """切分流水线统一输出：父块存全文表，子块算向量进 Qdrant。"""

    doc_id: str
    parents: list[ParentChunk]
    children: list[ChildChunk]
