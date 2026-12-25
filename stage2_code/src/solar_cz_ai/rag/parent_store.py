"""父文档块与文档版本哈希台账存储（SQLite 实现 + asyncio.to_thread 防阻塞事件循环）。"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from solar_cz_ai.schemas.rag_chunk import ParentChunk


class ParentStore(Protocol):
    """父块存储统一协议：开发与小体量用 SQLite，生产多副本可无缝替换为 Postgres。"""

    async def init_schema(self) -> None: ...

    async def get_doc_hash(self, doc_id: str) -> str | None: ...

    async def replace_document(
        self,
        *,
        doc_id: str,
        source_file: str,
        content_hash: str,
        parents: list[ParentChunk],
        child_count: int,
    ) -> None: ...

    async def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]: ...

    async def delete_document(self, doc_id: str) -> None: ...


class SQLiteParentStore:
    """基于标准库 sqlite3 的父块文本表与文档哈希登记表。

    所有同步磁盘 I/O 均通过 asyncio.to_thread 卸载到工作线程，防止阻塞 FastAPI 事件循环；
    每次连接显式 close，避免 Windows 下文件句柄被占用导致临时目录清理失败。
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema_sync(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS doc_registry (
                        doc_id TEXT PRIMARY KEY,
                        source_file TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        parent_count INTEGER NOT NULL,
                        child_count INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS parent_chunks (
                        parent_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        source_file TEXT NOT NULL,
                        parent_index INTEGER NOT NULL,
                        section_path TEXT NOT NULL,
                        block_type TEXT NOT NULL,
                        page_start INTEGER NOT NULL,
                        page_end INTEGER NOT NULL,
                        raw_text TEXT NOT NULL,
                        token_count INTEGER NOT NULL,
                        department TEXT NOT NULL,
                        clearance_level TEXT NOT NULL,
                        clearance_rank INTEGER NOT NULL,
                        workshop_scope TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_id
                    ON parent_chunks (doc_id)
                    """
                )
        finally:
            conn.close()

    def _get_doc_hash_sync(self, doc_id: str) -> str | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT content_hash FROM doc_registry WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return str(row["content_hash"]) if row is not None else None
        finally:
            conn.close()

    def _replace_document_sync(
        self,
        *,
        doc_id: str,
        source_file: str,
        content_hash: str,
        parents: list[ParentChunk],
        child_count: int,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.source_file,
                p.parent_index,
                p.section_path,
                p.block_type,
                p.page_span[0],
                p.page_span[1],
                p.raw_text,
                p.token_count,
                p.department,
                p.clearance_level,
                p.clearance_rank,
                p.workshop_scope,
            )
            for p in parents
        ]
        conn = self._connect()
        try:
            # 单事务内先删旧父块、再插新父块、最后更新哈希台账，保证原子一致性
            with conn:
                conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
                if rows:
                    conn.executemany(
                        """
                        INSERT INTO parent_chunks (
                            parent_id, doc_id, source_file, parent_index, section_path,
                            block_type, page_start, page_end, raw_text, token_count,
                            department, clearance_level, clearance_rank, workshop_scope
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                conn.execute(
                    """
                    INSERT INTO doc_registry (
                        doc_id, source_file, content_hash, parent_count, child_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        source_file = excluded.source_file,
                        content_hash = excluded.content_hash,
                        parent_count = excluded.parent_count,
                        child_count = excluded.child_count,
                        updated_at = excluded.updated_at
                    """,
                    (doc_id, source_file, content_hash, len(parents), child_count, now_iso),
                )
        finally:
            conn.close()

    def _get_parents_by_ids_sync(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        unique_ids = list(dict.fromkeys(parent_ids))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        finally:
            conn.close()

        result: dict[str, ParentChunk] = {}
        for row in rows:
            parent = ParentChunk(
                parent_id=row["parent_id"],
                doc_id=row["doc_id"],
                source_file=row["source_file"],
                parent_index=row["parent_index"],
                section_path=row["section_path"],
                block_type=row["block_type"],
                page_span=(row["page_start"], row["page_end"]),
                raw_text=row["raw_text"],
                token_count=row["token_count"],
                department=row["department"],
                clearance_level=row["clearance_level"],
                clearance_rank=row["clearance_rank"],
                workshop_scope=row["workshop_scope"],
            )
            result[parent.parent_id] = parent
        return result

    def _delete_document_sync(self, doc_id: str) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM doc_registry WHERE doc_id = ?", (doc_id,))
        finally:
            conn.close()

    async def init_schema(self) -> None:
        await asyncio.to_thread(self._init_schema_sync)

    async def get_doc_hash(self, doc_id: str) -> str | None:
        return await asyncio.to_thread(self._get_doc_hash_sync, doc_id)

    async def replace_document(
        self,
        *,
        doc_id: str,
        source_file: str,
        content_hash: str,
        parents: list[ParentChunk],
        child_count: int,
    ) -> None:
        await asyncio.to_thread(
            self._replace_document_sync,
            doc_id=doc_id,
            source_file=source_file,
            content_hash=content_hash,
            parents=parents,
            child_count=child_count,
        )

    async def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        return await asyncio.to_thread(self._get_parents_by_ids_sync, parent_ids)

    async def delete_document(self, doc_id: str) -> None:
        await asyncio.to_thread(self._delete_document_sync, doc_id)
