"""异步批量 Embedding 客户端（带并发限流、选择性指数退避重试与 index 保序）。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from typing import Any, Protocol

from openai import AsyncOpenAI
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from solar_cz_ai.gateway.resilience import is_retryable_llm_error

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


class EmbeddingClient(Protocol):
    """Embedding 客户端统一协议：便于生产 OpenAI 兼容网关与离线测试替身无缝切换。"""

    dimension: int

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatibleEmbedder:
    """面向 OpenAI / DashScope / 硅基流动 / 本地 vLLM 等兼容接口的异步批量向量化器。"""

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model: str,
        dimension: int,
        batch_size: int = 32,
        max_concurrency: int = 3,
        timeout: float = 30.0,
        dimensions: int | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency 必须大于 0")
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")

        self._client = client
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.dimensions = dimensions

    @retry(
        retry=retry_if_exception(is_retryable_llm_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.5, max=4.0),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _embed_single_batch(self, batch: list[str]) -> list[list[float]]:
        """请求单个批次：仅对 429 / 5xx / 网络超时重试，绝不重试 400 / 401 / CancelledError。"""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": batch,
            "timeout": self.timeout,
        }
        # openai 3.x 默认 Omit，仅在显式指定自定义维度时传入，避免网关拒绝 null 参数
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions

        resp = await self._client.embeddings.create(**kwargs)

        # 关键防错位：部分兼容网关不保证返回数组顺序与请求一致，必须按 item.index 重排
        ordered = sorted(resp.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]

        if len(vectors) != len(batch):
            raise ValueError(
                f"Embedding 返回条数不匹配：期望 {len(batch)} 条，实际 {len(vectors)} 条"
            )
        for idx, vec in enumerate(vectors):
            if len(vec) != self.dimension:
                raise ValueError(
                    f"Embedding 维度不匹配（batch[{idx}]）："
                    f"期望 {self.dimension} 维，实际 {len(vec)} 维"
                )
        return vectors

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量异步计算文本向量：提前拦截空白串，分批并用 Semaphore 控制并发上限。"""
        if not texts:
            return []

        for idx, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(
                    f"待向量化文本第 {idx} 条为空白字符串，已提前拦截以防上游返回 HTTP 400"
                )

        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        sem = asyncio.Semaphore(self.max_concurrency)

        async def run_batch(batch: list[str]) -> list[list[float]]:
            async with sem:
                return await self._embed_single_batch(batch)

        batch_results = await asyncio.gather(*(run_batch(b) for b in batches))
        return [vec for group in batch_results for vec in group]


class HashEmbeddingClient:
    """确定性哈希向量生成器（仅供离线单元测试与无 API Key 链路验证，严禁用于生产语义检索）。

    原理：提取中英文词元与 2-gram，经 SHA-256 映射到固定维度并做 L2 归一化，
    使相同文本余弦相似度为 1.0、词面重合高的文本具备更高正相似度。
    """

    def __init__(self, dimension: int = 128) -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")
        self.dimension = dimension

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        raw_tokens = _TOKEN_RE.findall(text.lower())
        features = list(raw_tokens)
        # 补充相邻 2-gram 特征，提高中文短语与章节编号（如 "1.3.3"、"状态值"）的局部匹配度
        for i in range(len(raw_tokens) - 1):
            features.append(f"{raw_tokens[i]}_{raw_tokens[i + 1]}")
        if not features:
            features = [text.strip().lower() or "empty"]

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(f"待向量化文本第 {idx} 条为空白字符串")
        return [self._encode_one(t) for t in texts]
