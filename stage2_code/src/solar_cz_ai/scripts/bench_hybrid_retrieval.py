"""Day 17 召回对比评测脚本：Pure Dense vs Pure BM25 vs Hybrid (Dense + BM25 + RRF)。

运行方式：
- 默认离线可控对比实验（零 API 成本，100% 可复现）：
  `uv run python -m solar_cz_ai.scripts.bench_hybrid_retrieval`
- 可选在线真实 Embedding 对比实验（需 .env 中配置可用的 EMBEDDING_API_KEY / EMBEDDING_MODEL）：
  `uv run python -m solar_cz_ai.scripts.bench_hybrid_retrieval --live`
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
from solar_cz_ai.rag.hybrid_retriever import HybridRetriever
from solar_cz_ai.rag.vector_store import QdrantVectorStore
from solar_cz_ai.schemas.rag_chunk import ChildChunk, make_deterministic_uuid


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    category: str  # "exact_code" | "semantic" | "hybrid"
    question: str
    expected_key: str


@dataclass(frozen=True)
class ChannelMetrics:
    recall_at_1: float
    recall_at_3: float
    mrr: float


@dataclass(frozen=True)
class QueryDetail:
    qid: str
    category: str
    question: str
    expected_key: str
    dense_rank: int | None
    bm25_rank: int | None
    hybrid_rank: int | None


@dataclass(frozen=True)
class BenchmarkReport:
    mode_label: str
    corpus_size: int
    query_count: int
    dense_metrics: ChannelMetrics
    bm25_metrics: ChannelMetrics
    hybrid_metrics: ChannelMetrics
    details: list[QueryDetail]


# 24 条光伏拉晶领域模拟切片：覆盖报警码、炉型、工单号与语义同义表述
_RAW_CORPUS: list[tuple[str, str, str, str]] = [
    # (key, source_file, section_path, text)
    ("alm_304", "jsg_alarm.pdf", "3.1 真空系统",
     "晶盛 JSG-1600 报警码 ALM-304：副室密封圈老化导致真空泄漏，"
     "抽真空速率下降，需保压检漏并更换氟胶圈。"),
    ("alm_305", "jsg_alarm.pdf", "3.2 真空系统",
     "晶盛 JSG-1600 报警码 ALM-305：主室真空泵油位偏低触发保护，"
     "需停泵补充真空泵油并核查排气滤芯。"),
    ("alm_306", "jsg_alarm.pdf", "3.3 真空系统",
     "晶盛 JSG-1800 报警码 ALM-306：节流阀开度反馈异常，压力闭环振荡，请校准蝶阀零点。"),
    ("alm_412", "jsg_alarm.pdf", "4.1 加热供电",
     "晶盛报警码 ALM-412：加热器三相电流不平衡超过 8%，排查石墨电极紧固螺栓与铜排接触电阻。"),
    ("alm_413", "jsg_alarm.pdf", "4.2 加热供电",
     "晶盛报警码 ALM-413：加热电源水冷流量不足，需清理板式换热器过滤网并检查流量开关。"),
    ("alm_501", "jsg_alarm.pdf", "5.1 提拉机构",
     "晶盛报警码 ALM-501：籽晶提升电机编码器丢脉冲，存在断线风险，应暂停等径并校验钢丝绳。"),
    ("sc_108", "songci_alarm.pdf", "2.1 测温回路",
     "松瓷 SONGCI-1600 报警码 SC-108：炉底热偶断偶或阻值飘移，"
     "测温值跳变，需停炉复测热偶补偿导线。"),
    ("sc_109", "songci_alarm.pdf", "2.2 测温回路",
     "松瓷 SONGCI-1600 报警码 SC-109：炉盖红外测温镜头被挥发物遮挡，需用无水乙醇擦拭石英视窗。"),
    ("sc_112", "songci_alarm.pdf", "2.5 氩气回路",
     "松瓷 SONGCI-1800 报警码 SC-112：氩气质量流量计零点漂移，"
     "导致稳流波动，需重新吹扫并做零点校准。"),
    ("sc_204", "songci_alarm.pdf", "3.2 坩埚升降",
     "松瓷报警码 SC-204：坩埚升降丝杠伺服过载，检查下轴密封波纹管阻力与润滑脂状态。"),
    ("wo_089", "shift_log.md", "交接记录",
     "工单 WO-20261217-089：拉晶一车间 WS-01 炉台 B002 "
     "上周已更换石英坩埚与主加热器，待复核保压曲线。"),
    ("wo_090", "shift_log.md", "交接记录",
     "工单 WO-20261217-090：拉晶一车间 WS-01 炉台 C003 例行清理副室积碳与热屏保温毡。"),
    ("wo_091", "shift_log.md", "交接记录",
     "工单 WO-20261217-091：拉晶二车间 WS-02 炉台 B002 完成晶棒掉棒排查，确认与籽晶夹头松动有关。"),
    ("dislocation_sop", "sop_pulling.pdf", "5.2 异常处置",
     "等径阶段发生位错或晶棱消失（俗称断线）时，应立即提速拉升化晶并回熔至肩部上方，连续三次须联系工艺。"),
    ("remelt_power", "sop_pulling.pdf", "4.1 复投规范",
     "单炉复投阶段加热功率严禁超过 98.5 kW，同时需将氩气流量稳定在 65 SLM 以上防止硅料氧化飞溅。"),
    ("hotzone_cooldown", "hotzone_maint.pdf", "1.3 安全红线",
     "拉晶结束停炉后，炉膛温度必须自然冷却降至 300 ℃ 以下"
     "方可开启主室炉门，严禁高温掀盖引发热震氧化。"),
    ("crucible_life", "consumables.pdf", "2.1 耗材寿命",
     "32 寸石英坩埚额定使用寿命为 15 炉次，达到 14 炉次时系统强制预警并在下一炉前安排预防性换锅。"),
    ("argon_purge", "sop_pulling.pdf", "2.2 抽空吹扫",
     "副室换料前应执行三次氩气置换吹扫，待压力恢复至常压且氧含量达标后再打开闸板阀。"),
    ("melt_shake", "quality_guide.pdf", "3.4 液面稳定性",
     "当液面晃动幅值大于 0.35mm 时属于高风险波动，易引发断棱和掉棒，应优先排查稳流与功率环异常。"),
    ("head_resistivity", "quality_guide.pdf", "4.1 质检指标",
     "单晶硅棒头尾电阻率与氧碳含量超标时，QA 主管须在系统内发起晶棒锁批判定单，严禁私自放行。"),
    ("jsg_1600_spec", "furnace_spec.pdf", "1.1 机型参数",
     "晶盛 JSG-1600 主流配置适配 32 寸热场与 1600mm 炉筒，标准投料量区间为 450 至 520 kg。"),
    ("jsg_1800_spec", "furnace_spec.pdf", "1.2 机型参数",
     "晶盛 JSG-1800 大热场机型适配 36 寸热场与 1800mm 炉筒，单炉装料能力提升至 680 kg。"),
    ("energy_kpi", "ops_kpi.pdf", "2.1 能耗管理",
     "为降低单晶公斤电耗成本，需优化引晶等待时长并减少无效复投炉次，每月按车间横向考核。"),
    ("safety_water", "safety_manual.pdf", "3.1 停水应急",
     "主循环冷却水压力骤降时，立即触发应急柴油泵切换并自动切断加热器直流输出，防止炉体过热。"),
]

# 10 条评测查询：5 条精确编号/专有名词 + 3 条纯语义同义改写 + 2 条编号与语义混合
EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery("Q01", "exact_code", "报警码 ALM-304 怎么处理？", "alm_304"),
    EvalQuery("Q02", "exact_code", "松瓷 SC-108 故障原因是什么？", "sc_108"),
    EvalQuery("Q03", "exact_code", "查工单 WO-20261217-089 的内容", "wo_089"),
    EvalQuery("Q04", "exact_code", "晶盛 JSG-1800 的装料量参数", "jsg_1800_spec"),
    EvalQuery("Q05", "exact_code", "松瓷 SC-112 是什么报警？", "sc_112"),
    EvalQuery("Q06", "semantic", "停炉以后温度降到多少才能开盖进人检修？", "hotzone_cooldown"),
    EvalQuery("Q07", "semantic", "晶棒拉一半棱线突然没了怎么办？", "dislocation_sop"),
    EvalQuery("Q08", "semantic", "容器快用满规定次数了需要提前换吗？", "crucible_life"),
    EvalQuery("Q09", "hybrid", "B002 上周换坩埚的工单记录在哪？", "wo_089"),
    EvalQuery("Q10", "hybrid", "ALM-412 电源三相不均怎么查？", "alm_412"),
]

# 概念语义词表：仅用于离线可控模拟，体现真实 Dense Embedding“擅长语义近义、弱于离散精确编号”的特征
_SEMANTIC_CONCEPTS: list[tuple[str, ...]] = [
    ("真空", "泄漏", "抽真空", "保压", "密封", "油位", "蝶阀", "压力"),
    ("加热", "电源", "电流", "供电", "冷却", "水冷", "散热"),
    ("报警", "报警码", "故障", "保护", "异常", "触发"),
    ("温度", "降温", "冷却", "开盖", "炉门", "开炉", "热震", "氧化", "停炉"),
    ("断线", "位错", "棱线", "晶棱", "化晶", "回熔", "掉了", "一半"),
    ("坩埚", "耗材", "寿命", "次数", "炉次", "容器", "用满", "更换", "换锅"),
    ("工单", "交接", "记录", "上周", "完成", "排查"),
    ("炉型", "装料", "投料", "热场", "炉筒", "参数", "规格", "配置"),
    ("测温", "热偶", "跳变", "视窗", "红外", "镜头"),
    ("氩气", "吹扫", "流量", "稳流", "置换"),
    ("复投", "功率", "飞溅", "氧化"),
    ("液面", "晃动", "波动", "掉棒", "断棱"),
    ("电阻率", "质检", "锁批", "超标", "qa"),
    ("电耗", "成本", "能耗", "考核"),
    ("晶盛", "jsg"),
    ("松瓷", "songci"),
]


class ConceptSemanticEmbedder:
    """离线可控概念语义向量器（仅供 Day 17 教学对比实验，非生产 Embedding 模型）。

    设计说明：故意忽略离散数字编号（模拟通用语义模型对 `ALM-304` 与 `ALM-305`、
    `WO-20261217-089` 与 `WO-20261217-090` 向量几乎重合的真实痛点），
    同时对“停炉开盖/降温”“棱线没了/断线”“容器用满/坩埚寿命”等语义簇给出高相似度。
    """

    def __init__(self) -> None:
        self.dimension = len(_SEMANTIC_CONCEPTS)

    def _encode_one(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * self.dimension
        for idx, keywords in enumerate(_SEMANTIC_CONCEPTS):
            hits = sum(1 for kw in keywords if kw in lowered)
            if hits > 0:
                vec[idx] = float(hits)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            # 避免全零向量在 Cosine 计算中无定义
            return [1.0 / math.sqrt(self.dimension)] * self.dimension
        return [v / norm for v in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


def build_benchmark_corpus() -> tuple[list[ChildChunk], dict[str, str]]:
    children: list[ChildChunk] = []
    key_by_chunk_id: dict[str, str] = {}
    for idx, (key, source_file, section_path, text) in enumerate(_RAW_CORPUS):
        cid = make_deterministic_uuid(f"bench:{key}")
        pid = make_deterministic_uuid(f"bench_parent:{key}")
        child = ChildChunk(
            chunk_id=cid,
            parent_id=pid,
            doc_id=f"doc_{key}",
            source_file=source_file,
            chunk_index=idx,
            section_path=section_path,
            block_type="text",
            page_no=(idx % 8) + 1,
            raw_text=text,
            embedding_text=f"[{source_file} | {section_path}]\n{text}",
            token_count=len(text),
            department="process_dept",
            clearance_level="L1_PUBLIC",
            clearance_rank=1,
            workshop_scope="ALL",
        )
        children.append(child)
        key_by_chunk_id[cid] = key
    return children, key_by_chunk_id


def _find_rank(keys: list[str], expected: str) -> int | None:
    try:
        return keys.index(expected) + 1
    except ValueError:
        return None


def _compute_metrics(ranks: list[int | None]) -> ChannelMetrics:
    n = len(ranks)
    r1 = sum(1 for r in ranks if r == 1) / n
    r3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None) / n
    return ChannelMetrics(recall_at_1=r1, recall_at_3=r3, mrr=mrr)


async def run_benchmark(
    embedder: EmbeddingClient,
    *,
    mode_label: str,
    rrf_k: int = 60,
    eval_top_k: int = 10,
) -> BenchmarkReport:
    children, key_by_cid = build_benchmark_corpus()
    vectors = await embedder.embed_texts([c.embedding_text for c in children])

    client = AsyncQdrantClient(location=":memory:")
    try:
        vstore = QdrantVectorStore(client, "day17_bench")
        await vstore.ensure_collection(vector_size=embedder.dimension)
        await vstore.upsert_children(children, vectors)

        bm25 = BM25Index()
        bm25.add_children(children)
        hybrid = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)

        dense_ranks: list[int | None] = []
        bm25_ranks: list[int | None] = []
        hybrid_ranks: list[int | None] = []
        details: list[QueryDetail] = []

        for q in EVAL_QUERIES:
            q_vec = (await embedder.embed_texts([q.question]))[0]
            # 生产护栏：传入 dense_score_threshold 挡住 0 分无关噪声混入 RRF 获得白嫖加分
            d_hits = await vstore.search_children(
                q_vec, top_k=eval_top_k, score_threshold=0.25
            )
            b_hits = await bm25.search(q.question, top_k=eval_top_k)
            h_hits = await hybrid.retrieve(
                q.question,
                top_k=eval_top_k,
                dense_top_k=eval_top_k,
                sparse_top_k=eval_top_k,
                dense_score_threshold=0.25,
                rrf_k=rrf_k,
            )

            d_rank = _find_rank([key_by_cid[h.chunk_id] for h in d_hits], q.expected_key)
            b_rank = _find_rank([key_by_cid[h.chunk_id] for h in b_hits], q.expected_key)
            h_rank = _find_rank([key_by_cid[h.child.chunk_id] for h in h_hits], q.expected_key)

            dense_ranks.append(d_rank)
            bm25_ranks.append(b_rank)
            hybrid_ranks.append(h_rank)
            details.append(
                QueryDetail(
                    qid=q.qid,
                    category=q.category,
                    question=q.question,
                    expected_key=q.expected_key,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                    hybrid_rank=h_rank,
                )
            )

        return BenchmarkReport(
            mode_label=mode_label,
            corpus_size=len(children),
            query_count=len(EVAL_QUERIES),
            dense_metrics=_compute_metrics(dense_ranks),
            bm25_metrics=_compute_metrics(bm25_ranks),
            hybrid_metrics=_compute_metrics(hybrid_ranks),
            details=details,
        )
    finally:
        await client.close()


def _fmt_rank(r: int | None) -> str:
    return f"#{r}" if r is not None else "未命中"


def print_report(report: BenchmarkReport) -> None:
    print(f"=== Day 17 混合检索对比评测 [{report.mode_label}] ===")
    print(f"语料规模: {report.corpus_size} 条光伏拉晶切片 | 评测查询: {report.query_count} 条\n")
    print(f"{'检索方案':<26}{'Recall@1':>12}{'Recall@3':>12}{'MRR':>12}")
    print("-" * 62)
    for name, m in (
        ("Pure Dense", report.dense_metrics),
        ("Pure BM25", report.bm25_metrics),
        ("Hybrid (Dense+BM25+RRF)", report.hybrid_metrics),
    ):
        print(f"{name:<26}{m.recall_at_1:>11.1%}{m.recall_at_3:>11.1%}{m.mrr:>12.3f}")
    print("\n--- 逐题命中名次明细 ---")
    print(
        f"{'QID':<5}{'类型':<12}{'期望切片':<18}{'Dense':<9}{'BM25':<9}{'Hybrid':<9}问题"
    )
    print("-" * 92)
    for d in report.details:
        print(
            f"{d.qid:<5}{d.category:<12}{d.expected_key:<18}"
            f"{_fmt_rank(d.dense_rank):<9}{_fmt_rank(d.bm25_rank):<9}"
            f"{_fmt_rank(d.hybrid_rank):<9}{d.question}"
        )


async def _run_live() -> None:
    settings = get_settings()
    api_key = (
        settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key is not None
        else settings.llm_primary_api_key.get_secret_value()
    )
    base_url = settings.embedding_base_url or settings.llm_primary_base_url
    model = settings.embedding_model

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    try:
        # 先探针取 1 条向量确定真实返回维度，兼容未显式配置 embedding_dimensions 的网关
        probe_kwargs: dict[str, object] = {"model": model, "input": ["维度探针"], "timeout": 20.0}
        if settings.embedding_dimensions is not None:
            probe_kwargs["dimensions"] = settings.embedding_dimensions
        probe_resp = await client.embeddings.create(**probe_kwargs)  # type: ignore[arg-type]
        dim = len(probe_resp.data[0].embedding)

        embedder = OpenAICompatibleEmbedder(
            client,
            model=model,
            dimension=dim,
            dimensions=settings.embedding_dimensions,
        )
        report = await run_benchmark(embedder, mode_label=f"live:{model} ({dim}d)")
        print_report(report)
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 17 混合检索召回对比评测")
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用 .env 中的 Embedding API 配置跑真实在线向量对比实验",
    )
    args = parser.parse_args()
    if args.live:
        asyncio.run(_run_live())
    else:
        report = asyncio.run(
            run_benchmark(ConceptSemanticEmbedder(), mode_label="offline:ConceptSemanticEmbedder")
        )
        print_report(report)


if __name__ == "__main__":
    main()
