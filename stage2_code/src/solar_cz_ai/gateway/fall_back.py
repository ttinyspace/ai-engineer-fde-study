
import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import openai

from solar_cz_ai.gateway.resilience import call_llm_with_retry, is_retryable_llm_error

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class LLMTarget:
    name: str
    client: openai.AsyncOpenAI
    model: str
    timeout: float = 12.0

@dataclass(frozen=True)
class LLMCallResult:
    content: str
    actual_model: str
    degraded: bool
    failed_models: list[str]



async def call_with_fallback(
    targets: list[LLMTarget],
    messages: list[dict[str, str]],
) -> LLMCallResult:

    failed_models = []
    last_exc: Exception | None = None
    # 循环调用模型
    for idx, target in enumerate(targets):

        try:
            content = await call_llm_with_retry(
                target.client,
                model=target.model,
                messages=messages,
                timeout=target.timeout,
            )

            return LLMCallResult(
                content=content,
                actual_model=target.model,
                degraded=idx > 0,
                failed_models=failed_models,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not is_retryable_llm_error(e):
                raise

            failed_models.append(target.model)
            last_exc = e
            logger.warning(
                "候选目标 [%s:%s] 重试耗尽，准备降级下一级候选。失败原因=%s",
                target.name,
                target.model,
                type(e).__name__,
            )
    raise RuntimeError(f"所有模型均调用失败: {failed_models}") from last_exc


async def call_with_stream_fallback(
    targets: list[LLMTarget],
    messages: list[dict[str, str]],
    *,
    first_token_timeout: float = 20.0
)-> tuple[Any, Any, LLMTarget, bool]:


    failed_models = []
    last_exc: Exception | None = None

    for idx, target in enumerate(targets):
        stream = None
        try:
            stream=await asyncio.wait_for(
                target.client.chat.completions.create(
                    model=target.model,
                    messages=messages,
                    stream=True
                ),
                timeout=target.timeout
            )

            stream_iter=stream.__aiter__()
            first_chunk=await asyncio.wait_for(
                stream_iter.__anext__(),
                timeout=first_token_timeout
            )

            return stream,first_chunk,target,(idx>0)
        except asyncio.CancelledError:
            if stream is not None:
                await stream.close()
            raise
        except Exception as e:
            if stream is not None:
                await stream.close()

            if not is_retryable_llm_error(e):
                raise

            failed_models.append(target.model)
            last_exc = e
            logger.warning(
                "流式候选[%s:%s] 首包连接失败，尝试降级下一候选: %s",
                target.name,
                target.model,
                type(e).__name__
            )

    raise RuntimeError(f"流式接口所有候选模型均失败: {failed_models}") from last_exc

