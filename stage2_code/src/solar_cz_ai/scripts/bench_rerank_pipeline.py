"""Day 18 漏斗精排与查询改写对比评测脚本：Hybrid 粗排 Top-30 -> Rerank 精排 Top-5。

运行方式：
- 默认离线可控对比实验（零 API 成本，100% 可复现）：
  `uv run python -m solar_cz_ai.scripts.bench_rerank_pipeline`
- 可选在线真实对比实验（使用 .env 中的 Embedding + /v1/rerank + LLM 改写模型）：
  `uv run python -m solar_cz_ai.scripts.bench_rerank_pipeline --live`
  `uv run python -m solar_cz_ai.scripts.bench_rerank_pipeline --live --rerank-model <model>`
"""

from __future__ import annotations

import argparse
import asyncio
import math
from dataclasses import dataclass

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from solar_cz_ai.core.config import get_settings
from solar_cz_ai.rag.bm25_retriever import BM25Index
from solar_cz_ai.rag.embedder import EmbeddingClient, OpenAICompatibleEmbedder
from solar_cz_ai.rag.hybrid_retriever import HybridRetriever, to_retrieved_children
from solar_cz_ai.rag.query_rewriter import (
    ChatTurn,
    QueryRewriter,
    QueryRewriteResult,
)
from solar_cz_ai.rag.reranker import (
    LexicalCrossReranker,
    OpenAICompatibleReranker,
    RerankClient,
    RerankPipeline,
)
from solar_cz_ai.rag.vector_store import QdrantVectorStore
from solar_cz_ai.scripts.bench_hybrid_retrieval import (
    EVAL_QUERIES,
    ConceptSemanticEmbedder,
    build_benchmark_corpus,
)

# 分级相关度标注（供 Precision@K 与 NDCG@K 计算）：
# 2 = 完全相关的主目标答案切片；1 = 同系统/同炉型/密切关联的补充参考切片；其余默认 0 = 无关
GRADED_RELEVANCE: dict[str, dict[str, int]] = {
    "Q01": {"alm_304": 2, "alm_305": 1, "jsg_1600_spec": 1},
    "Q02": {"sc_108": 2, "sc_109": 1},
    "Q03": {"wo_089": 2, "wo_090": 1},
    "Q04": {"jsg_1800_spec": 2, "jsg_1600_spec": 1},
    "Q05": {"sc_112": 2},
    "Q06": {"hotzone_cooldown": 2},
    "Q07": {"dislocation_sop": 2, "melt_shake": 1},
    "Q08": {"crucible_life": 2, "wo_089": 1},
    "Q09": {"wo_089": 2, "wo_091": 1},
    "Q10": {"alm_412": 2, "alm_413": 1},
}


@dataclass(frozen=True)
class FunnelMetrics:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    precision_at_5: float
    ndcg_at_5: float
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class RerankQueryDetail:
    qid: str
    category: str
    question: str
    expected_key: str
    coarse_rank: int | None
    rerank_rank: int | None
    top1_score: float | None
    top2_score: float | None
    expected_score: float | None
    rerank_latency_ms: float
    used_fallback: bool


@dataclass(frozen=True)
class RerankBenchmarkReport:
    mode_label: str
    rerank_model: str
    corpus_size: int
    query_count: int
    coarse_metrics: FunnelMetrics
    rerank_metrics: FunnelMetrics
    details: list[RerankQueryDetail]


def compute_precision_at_k(
    ranked_keys: list[str],
    rel_map: dict[str, int],
    k: int = 5,
) -> float:
    """计算前 K 名中相关切片（rel >= 1）占比。"""
    if k <= 0:
        raise ValueError("k 必须大于 0")
    top_slice = ranked_keys[:k]
    if not top_slice:
        return 0.0
    hits = sum(1 for key in top_slice if rel_map.get(key, 0) >= 1)
    return hits / k


def compute_ndcg_at_k(
    ranked_keys: list[str],
    rel_map: dict[str, int],
    k: int = 5,
) -> float:
    """计算线性增益版 NDCG@K：DCG@K = sum(rel_i / log2(i + 1))。

    与 Day 18-02 讲义及 HTML 交互验算台公式 100% 保持一致。
    """
    if k <= 0:
        raise ValueError("k 必须大于 0")

    def _dcg(rels: list[int]) -> float:
        return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels[:k]))

    actual_rels = [rel_map.get(key, 0) for key in ranked_keys[:k]]
    ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
    idcg = _dcg(ideal_rels)
    if idcg <= 0.0:
        return 0.0
    return _dcg(actual_rels) / idcg


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def _find_rank(keys: list[str], expected: str) -> int | None:
    try:
        return keys.index(expected) + 1
    except ValueError:
        return None


def _aggregate_metrics(
    ranked_lists: list[list[str]],
    expected_keys: list[str],
    rel_maps: list[dict[str, int]],
    latencies_ms: list[float],
    *,
    k: int = 5,
) -> FunnelMetrics:
    n = len(expected_keys)
    ranks = [_find_rank(keys, exp) for keys, exp in zip(ranked_lists, expected_keys, strict=True)]
    r1 = sum(1 for r in ranks if r == 1) / n
    r3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    r5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None) / n
    p5 = sum(
        compute_precision_at_k(keys, rm, k=k)
        for keys, rm in zip(ranked_lists, rel_maps, strict=True)
    ) / n
    ndcg5 = sum(
        compute_ndcg_at_k(keys, rm, k=k)
        for keys, rm in zip(ranked_lists, rel_maps, strict=True)
    ) / n
    return FunnelMetrics(
        recall_at_1=r1,
        recall_at_3=r3,
        recall_at_5=r5,
        mrr=mrr,
        precision_at_5=p5,
        ndcg_at_5=ndcg5,
        p50_ms=_percentile(latencies_ms, 50),
        p95_ms=_percentile(latencies_ms, 95),
    )


async def run_rerank_benchmark(
    embedder: EmbeddingClient,
    rerank_client: RerankClient,
    *,
    mode_label: str,
    apply_sigmoid: bool = False,
    coarse_top_k: int = 30,
    rerank_top_k: int = 5,
    rrf_k: int = 60,
    dense_score_threshold: float | None = 0.25,
    rerank_timeout_seconds: float = 10.0,
) -> RerankBenchmarkReport:
    children, key_by_cid = build_benchmark_corpus()
    vectors = await embedder.embed_texts([c.embedding_text for c in children])

    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        vstore = QdrantVectorStore(qdrant, "day18_rerank_bench")
        await vstore.ensure_collection(vector_size=embedder.dimension)
        await vstore.upsert_children(children, vectors)

        bm25 = BM25Index()
        bm25.add_children(children)
        hybrid = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)
        pipeline = RerankPipeline(
            client=rerank_client,
            apply_sigmoid=apply_sigmoid,
            timeout_seconds=rerank_timeout_seconds,
            max_per_parent=2,
            max_candidates=coarse_top_k,
        )

        coarse_lists: list[list[str]] = []
        rerank_lists: list[list[str]] = []
        expected_keys: list[str] = []
        rel_maps: list[dict[str, int]] = []
        rerank_latencies: list[float] = []
        details: list[RerankQueryDetail] = []

        for q in EVAL_QUERIES:
            fused = await hybrid.retrieve(
                q.question,
                top_k=coarse_top_k,
                dense_top_k=coarse_top_k,
                sparse_top_k=coarse_top_k,
                dense_score_threshold=dense_score_threshold,
                rrf_k=rrf_k,
            )
            coarse_children = to_retrieved_children(fused)
            coarse_keys = [key_by_cid[c.chunk_id] for c in coarse_children]

            outcome = await pipeline.rerank(
                q.question,
                coarse_children,
                top_k=rerank_top_k,
                timeout_seconds=rerank_timeout_seconds,
            )
            rerank_keys = [key_by_cid[r.child.chunk_id] for r in outcome.items]
            score_by_key = {key_by_cid[r.child.chunk_id]: r.rerank_score for r in outcome.items}

            coarse_lists.append(coarse_keys)
            rerank_lists.append(rerank_keys)
            expected_keys.append(q.expected_key)
            rel_maps.append(GRADED_RELEVANCE.get(q.qid, {q.expected_key: 2}))
            rerank_latencies.append(outcome.latency_ms)

            details.append(
                RerankQueryDetail(
                    qid=q.qid,
                    category=q.category,
                    question=q.question,
                    expected_key=q.expected_key,
                    coarse_rank=_find_rank(coarse_keys, q.expected_key),
                    rerank_rank=_find_rank(rerank_keys, q.expected_key),
                    top1_score=outcome.items[0].rerank_score if outcome.items else None,
                    top2_score=outcome.items[1].rerank_score if len(outcome.items) > 1 else None,
                    expected_score=score_by_key.get(q.expected_key),
                    rerank_latency_ms=outcome.latency_ms,
                    used_fallback=outcome.used_fallback,
                )
            )

        return RerankBenchmarkReport(
            mode_label=mode_label,
            rerank_model=rerank_client.model_name,
            corpus_size=len(children),
            query_count=len(EVAL_QUERIES),
            coarse_metrics=_aggregate_metrics(
                coarse_lists, expected_keys, rel_maps, [0.0] * len(EVAL_QUERIES), k=rerank_top_k
            ),
            rerank_metrics=_aggregate_metrics(
                rerank_lists, expected_keys, rel_maps, rerank_latencies, k=rerank_top_k
            ),
            details=details,
        )
    finally:
        await qdrant.close()


def _fmt_rank(rank: int | None) -> str:
    return f"#{rank}" if rank is not None else "未命中"


def _fmt_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "-"


def print_rerank_report(report: RerankBenchmarkReport) -> None:
    print(f"\n=== Day 18 两阶段漏斗评测 [{report.mode_label}] ===")
    print(
        f"语料: {report.corpus_size} 条切片 | 查询: {report.query_count} 条 | "
        f"精排: {report.rerank_model}\n"
    )
    print(
        f"{'阶段方案':<26}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>9}"
        f"{'P@5':>8}{'NDCG@5':>9}{'P50(ms)':>10}{'P95(ms)':>10}"
    )
    print("-" * 96)
    for label, m in (
        ("Hybrid 粗排 (RRF)", report.coarse_metrics),
        ("Hybrid + Rerank (Top-5)", report.rerank_metrics),
    ):
        print(
            f"{label:<26}{m.recall_at_1:>7.1%}{m.recall_at_3:>7.1%}{m.recall_at_5:>7.1%}"
            f"{m.mrr:>9.3f}{m.precision_at_5:>7.1%}{m.ndcg_at_5:>9.3f}"
            f"{m.p50_ms:>10.1f}{m.p95_ms:>10.1f}"
        )

    print("\n--- 逐题名次与精排得分明细 ---")
    print(
        f"{'QID':<5}{'类型':<11}{'期望切片':<17}{'粗排':<7}{'精排':<7}"
        f"{'Top1分':>9}{'Top2分':>9}{'目标分':>9}{'耗时ms':>9}  降级"
    )
    print("-" * 98)
    for d in report.details:
        print(
            f"{d.qid:<5}{d.category:<11}{d.expected_key:<17}"
            f"{_fmt_rank(d.coarse_rank):<7}{_fmt_rank(d.rerank_rank):<7}"
            f"{_fmt_score(d.top1_score):>9}{_fmt_score(d.top2_score):>9}"
            f"{_fmt_score(d.expected_score):>9}{d.rerank_latency_ms:>9.1f}  "
            f"{'YES' if d.used_fallback else 'NO'}"
        )


async def _run_rewrite_probe_live(
    openai_client: AsyncOpenAI,
    model: str,
) -> list[QueryRewriteResult]:
    rewriter = QueryRewriter(
        openai_client=openai_client,
        model=model,
        timeout_seconds=12.0,
    )
    cases: list[tuple[str, str, list[ChatTurn]]] = [
        ("单轮明确编号短路", "报警码 ALM-304 怎么处理？", []),
        (
            "多轮指代消解",
            "那它换完密封圈后要保压多久？",
            [
                ChatTurn(role="user", content="晶盛 JSG-1600 报 ALM-304 怎么处理？"),
                ChatTurn(
                    role="assistant",
                    content="副室密封圈老化导致真空泄漏，需保压检漏并更换氟胶圈。",
                ),
            ],
        ),
        (
            "话题切换防污染",
            "松瓷 SC-108 是什么报警？",
            [
                ChatTurn(role="user", content="晶盛 JSG-1600 报 ALM-304 怎么处理？"),
                ChatTurn(role="assistant", content="副室密封圈老化导致真空泄漏。"),
            ],
        ),
        (
            "一句话多意图拆解",
            "拉晶断线怎么处置，顺便查 B002 上周换锅工单和 JSG-1800 装料量",
            [],
        ),
    ]

    print(f"\n=== Day 18 查询改写实测 [model={model}] ===")
    results: list[QueryRewriteResult] = []
    for title, question, history in cases:
        res = await rewriter.rewrite(question, history)
        results.append(res)
        print(
            f"- [{title}] mode={res.route_mode} bypassed={res.bypassed_llm} "
            f"switched={res.is_topic_switched} fallback={res.used_fallback} "
            f"repaired={res.missing_codes_repaired} latency={res.latency_ms:.1f}ms "
            f"tok(in/out/reason)={res.usage_prompt_tokens}/{res.usage_completion_tokens}/"
            f"{res.usage_reasoning_tokens}"
        )
        print(f"    canonical: {res.canonical_query}")
        print(f"    sub_queries: {res.sub_queries}")
    return results


async def _run_live(rerank_model: str | None, skip_rewrite: bool) -> None:
    settings = get_settings()
    emb_key = (
        settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key is not None
        else settings.llm_primary_api_key.get_secret_value()
    )
    emb_base = settings.embedding_base_url or settings.llm_primary_base_url
    emb_model = settings.embedding_model

    rr_key = (
        settings.rerank_api_key.get_secret_value()
        if settings.rerank_api_key is not None
        else settings.llm_primary_api_key.get_secret_value()
    )
    rr_base = settings.rerank_base_url or settings.llm_primary_base_url
    rr_model = rerank_model or settings.rerank_model
    rw_model = settings.query_rewrite_model or settings.llm_primary_model

    openai_client = AsyncOpenAI(api_key=emb_key, base_url=emb_base)
    rerank_client = OpenAICompatibleReranker(
        api_key=rr_key,
        base_url=rr_base,
        model=rr_model,
        timeout_seconds=12.0,
    )
    try:
        probe_kwargs: dict[str, object] = {
            "model": emb_model,
            "input": ["维度探针"],
            "timeout": 20.0,
        }
        if settings.embedding_dimensions is not None:
            probe_kwargs["dimensions"] = settings.embedding_dimensions
        probe_resp = await openai_client.embeddings.create(**probe_kwargs)  # type: ignore[arg-type]
        dim = len(probe_resp.data[0].embedding)

        embedder = OpenAICompatibleEmbedder(
            openai_client,
            model=emb_model,
            dimension=dim,
            dimensions=settings.embedding_dimensions,
        )
        report = await run_rerank_benchmark(
            embedder,
            rerank_client,
            mode_label=f"live:{emb_model}({dim}d)+{rr_model}",
            apply_sigmoid=False,
            rerank_timeout_seconds=12.0,
        )
        print_rerank_report(report)

        if not skip_rewrite:
            rw_client = AsyncOpenAI(
                api_key=settings.llm_primary_api_key.get_secret_value(),
                base_url=settings.llm_primary_base_url,
            )
            try:
                await _run_rewrite_probe_live(rw_client, rw_model)
            finally:
                await rw_client.close()
    finally:
        await rerank_client.aclose()
        await openai_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 18 查询改写与漏斗精排对比评测")
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用 .env 中的 Embedding + /v1/rerank + LLM 改写模型执行真实在线评测",
    )
    parser.add_argument(
        "--rerank-model",
        type=str,
        default=None,
        help="可选覆盖精排模型名（如 qwen3-reranker-8b / cohere-rerank-v4.0-fast）",
    )
    parser.add_argument(
        "--skip-rewrite",
        action="store_true",
        help="--live 模式下跳过 4 条 Query 改写实测，仅跑精排漏斗评测",
    )
    args = parser.parse_args()
    if args.live:
        asyncio.run(_run_live(args.rerank_model, args.skip_rewrite))
    else:
        report = asyncio.run(
            run_rerank_benchmark(
                ConceptSemanticEmbedder(),
                LexicalCrossReranker(),
                mode_label="offline:ConceptSemanticEmbedder+LexicalCrossReranker",
                apply_sigmoid=True,
                rerank_timeout_seconds=5.0,
            )
        )
        print_rerank_report(report)


if __name__ == "__main__":
    main()
