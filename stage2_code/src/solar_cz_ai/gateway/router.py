"""Solar-CZ AI Hub 多模型混合路由器（规则快筛 + 灰区小模型分类 + 安全兜底）。

设计原则：
1. 零开销规则优先处理明确的高危/超长/纯寒暄流量，削减分类器“延迟税”。
2. 灰区问句交由低成本小模型在短超时保护（默认 2.0s）内完成语义分级。
3. Fail-Safe 兜底：分类器一旦超时、报错或返回非法 JSON，自动降级为 STANDARD 档位，
   绝不因为路由器抖动导致主业务接口 500 失败。
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)


class ModelTier(StrEnum):
    """网关抽象模型档位。"""

    FAST = "fast"
    STANDARD = "standard"
    REASONING = "reasoning"


@dataclass(frozen=True)
class ModelProfile:
    """某个档位对应的完整上游模型执行档案（不可变）。"""

    tier: ModelTier
    primary_model: str
    fallback_model: str
    timeout_seconds: float
    is_reasoning_model: bool  # 供 Prompt 构造与采样参数（如是否传 temperature）做区分
    est_input_cost_per_1m_usd: float   # 仅用于估算参考与成本对比看板
    est_output_cost_per_1m_usd: float


@dataclass(frozen=True)
class RouteDecision:
    """一次路由判决的完整结果与可观测元数据。"""

    profile: ModelProfile
    route_source: Literal["explicit_override", "rule_fast_path", "llm_classifier", "safe_fallback"]
    reason: str
    routing_latency_ms: float


class RouteClassification(BaseModel):
    """灰区小模型分类器的结构化输出契约。"""

    tier: Literal["fast", "standard", "reasoning"]
    reason: str = Field(max_length=80)


# 默认三档模型档案表（实际生产也可从 Settings / 配置文件注入覆盖）
DEFAULT_MODEL_PROFILES: dict[ModelTier, ModelProfile] = {
    ModelTier.FAST: ModelProfile(
        tier=ModelTier.FAST,
        primary_model="gpt-4o-mini",
        fallback_model="deepseek-chat",
        timeout_seconds=15.0,
        is_reasoning_model=False,
        est_input_cost_per_1m_usd=0.15,
        est_output_cost_per_1m_usd=0.60,
    ),
    ModelTier.STANDARD: ModelProfile(
        tier=ModelTier.STANDARD,
        primary_model="deepseek-chat",
        fallback_model="gpt-4o-mini",
        timeout_seconds=30.0,
        is_reasoning_model=False,
        est_input_cost_per_1m_usd=0.27,
        est_output_cost_per_1m_usd=1.10,
    ),
    ModelTier.REASONING: ModelProfile(
        tier=ModelTier.REASONING,
        primary_model="deepseek-reasoner",
        fallback_model="deepseek-chat",
        timeout_seconds=90.0,  # 推理模型深度思考耗时更长，需给足超时窗口
        is_reasoning_model=True,
        est_input_cost_per_1m_usd=0.55,
        est_output_cost_per_1m_usd=2.19,
    ),
}

# 确定性特征词表：宁可把真实安全风险稳稳送进强档，也不让快模型冒险误判
_HIGH_RISK_KEYWORDS: tuple[str, ...] = (
    "停炉",
    "急停",
    "安全红线",
    "断棱",
    "漏硅",
    "热场老化",
    "根因",
    "耦合",
    "对比分析",
    "事故复盘",
)

_SIMPLE_GREETINGS: frozenset[str] = frozenset(
    {"你好", "您好", "在吗", "谢谢", "多谢", "收到", "hello", "hi", "thanks"}
)

_SIMPLE_REWRITE_PREFIXES: tuple[str, ...] = (
    "翻译",
    "润色",
    "改写",
    "缩写",
    "帮我整理格式",
)

_CLASSIFIER_SYSTEM_PROMPT = (
    "你是工业 AI 网关的请求复杂度分类器。请严格输出唯一合法 JSON 对象，格式为："
    '{"tier": "fast" | "standard" | "reasoning", "reason": "不超过25字的简短理由"}。\n'
    "分档标准：\n"
    "- fast：纯闲聊寒暄、通用概念解释、文本翻译/润色，不需要查实时业务数据或复杂推导；\n"
    "- standard：常规单炉指标查询、单条工单摘要、事实检索；\n"
    "- reasoning：多参数因果分析、跨报警归因、停炉/提速决策建议、复杂对比推理。"
)


class HybridModelRouter:
    """两级混合模型路由器：本地规则快筛 + 限时轻量语义分类器。"""

    def __init__(
        self,
        *,
        classifier_client: AsyncOpenAI | None = None,
        classifier_model: str = "gpt-4o-mini",
        classifier_timeout_seconds: float = 2.0,
        profiles: dict[ModelTier, ModelProfile] | None = None,
    ) -> None:
        # 注意：若不传 classifier_client（例如纯离线单测或仅跑规则模式），灰区自动走 STANDARD 兜底
        self._classifier_client = classifier_client
        self._classifier_model = classifier_model
        self._classifier_timeout = classifier_timeout_seconds
        self._profiles = profiles or DEFAULT_MODEL_PROFILES

    async def route(
        self,
        *,
        query: str,
        tools_count: int = 0,
        context_chars: int = 0,
        forced_tier: ModelTier | None = None,
    ) -> RouteDecision:
        """根据问题特征与上下文体量，返回最合适的模型档案与路由来源。"""
        start = time.perf_counter()
        cleaned_query = query.strip()

        # 0. 调用方显式指定档位时直接放行（如前端勾选了“深度诊断模式”）
        if forced_tier is not None:
            return self._build_decision(
                tier=forced_tier,
                source="explicit_override",
                reason=f"调用方显式指定档位 {forced_tier}",
                start=start,
            )

        # 1. 本地零延迟规则快筛（消化 60%~70% 确定流量）
        rule_hit = self._match_fast_rules(
            cleaned_query=cleaned_query,
            tools_count=tools_count,
            context_chars=context_chars,
        )
        if rule_hit is not None:
            tier, reason = rule_hit
            return self._build_decision(
                tier=tier,
                source="rule_fast_path",
                reason=reason,
                start=start,
            )

        # 2. 灰区问句：若未配置分类器客户端，直接安全兜底到 STANDARD
        if self._classifier_client is None:
            return self._build_decision(
                tier=ModelTier.STANDARD,
                source="safe_fallback",
                reason="未配置语义分类器客户端，走默认标准档",
                start=start,
            )

        # 3. 灰区走轻量分类器，严格限制超时并在异常时安全降级
        try:
            classification = await asyncio.wait_for(
                self._classify_with_llm(cleaned_query, tools_count=tools_count),
                timeout=self._classifier_timeout,
            )
            return self._build_decision(
                tier=ModelTier(classification.tier),
                source="llm_classifier",
                reason=classification.reason,
                start=start,
            )
        except TimeoutError:
            logger.warning(
                "Router classifier timed out after %.2fs; falling back to STANDARD.",
                self._classifier_timeout,
            )
            return self._build_decision(
                tier=ModelTier.STANDARD,
                source="safe_fallback",
                reason=f"分类器超时(>{self._classifier_timeout}s)安全降级",
                start=start,
            )
        except (ValidationError, json.JSONDecodeError, Exception) as exc:
            # 生产中故意吞掉分类器本身异常，记录警告日志并兜底，防止路由器成为单点故障
            logger.warning("Router classifier failed (%s); falling back to STANDARD.", exc)
            return self._build_decision(
                tier=ModelTier.STANDARD,
                source="safe_fallback",
                reason="分类器异常安全降级",
                start=start,
            )

    def _match_fast_rules(
        self,
        *,
        cleaned_query: str,
        tools_count: int,
        context_chars: int,
    ) -> tuple[ModelTier, str] | None:
        """零外部调用的确定性规则快筛，未命中则返回 None 进入灰区。"""
        total_chars = len(cleaned_query) + context_chars

        # 高风险/高复杂特征：多工具、超长上下文或工业安全红线词 -> 强推理档
        if tools_count >= 2:
            return ModelTier.REASONING, f"挂载工具数={tools_count} >= 2"
        if total_chars >= 2500:
            return ModelTier.REASONING, f"总输入字符数={total_chars} >= 2500"
        for kw in _HIGH_RISK_KEYWORDS:
            if kw in cleaned_query:
                return ModelTier.REASONING, f"命中高危/复杂关键词: {kw}"

        # 纯寒暄（无工具且非常短）-> 极速档
        normalized = cleaned_query.lower().rstrip("！!。.?？~ ")
        if tools_count == 0 and len(normalized) <= 12 and normalized in _SIMPLE_GREETINGS:
            return ModelTier.FAST, "命中纯寒暄白名单"

        # 显式轻量文本加工指令（无工具且总长可控）-> 极速档
        if (
            tools_count == 0
            and total_chars <= 800
            and cleaned_query.startswith(_SIMPLE_REWRITE_PREFIXES)
        ):
            return ModelTier.FAST, "命中轻量文本改写/翻译前缀"

        return None

    async def _classify_with_llm(
        self,
        cleaned_query: str,
        *,
        tools_count: int,
    ) -> RouteClassification:
        """调用轻量小模型做三档分类。"""
        assert self._classifier_client is not None
        user_msg = f"可用工具数量: {tools_count}\n用户问题: {cleaned_query[:600]}"
        resp = await self._classifier_client.chat.completions.create(
            model=self._classifier_model,
            temperature=0.0,
            max_tokens=80,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _CLASSIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw_content = resp.choices[0].message.content or "{}"
        return RouteClassification.model_validate(json.loads(raw_content))

    def _build_decision(
        self,
        *,
        tier: ModelTier,
        source: Literal["explicit_override", "rule_fast_path", "llm_classifier", "safe_fallback"],
        reason: str,
        start: float,
    ) -> RouteDecision:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RouteDecision(
            profile=self._profiles[tier],
            route_source=source,
            reason=reason,
            routing_latency_ms=round(elapsed_ms, 2),
        )