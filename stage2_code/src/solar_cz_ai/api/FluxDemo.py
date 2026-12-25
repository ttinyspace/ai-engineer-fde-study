import asyncio
import json
import logging
from datetime import UTC, datetime

import openai
from fastapi import APIRouter, Request
from starlette.responses import StreamingResponse

from solar_cz_ai.core.config import get_settings
from solar_cz_ai.gateway.fall_back import LLMTarget, call_with_stream_fallback
from solar_cz_ai.schemas.ChatRequest import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/flux")

FIRST_TOKEN_TIMEOUT_SEC = 45.0  # 首包超时（兼顾思考模型）
CHUNK_TIMEOUT_SEC = 15.0        # 包间超时（吐字后卡死 15s 立刻断开）

def format_sse_error(
    *, error_code: str, message: str, trace_id: str, retryable: bool
) -> str:
    payload = json.dumps(
        {
            "error_code": error_code,
            "message": message,
            "trace_id": trace_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "retryable": retryable,
        },
        ensure_ascii=False,
    )
    return f"event: error\ndata: {payload}\n\n"


@router.post("/print")
async def ptLine(request: Request,chat: ChatRequest):



    return StreamingResponse(
        sse_event_generator(request,chat),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 关键：禁用 Nginx 代理缓冲，确保实时推送
        }
    )


async def sse_event_generator(request: Request,chat: ChatRequest):
    # 获取连接池对象
    client = request.app.state.openAI_client
    client_fallback = request.app.state.openAI_fallback_client
    trace_id: str = getattr(request.state, "trace_id", "")

    settings = get_settings()
    targets = [
        LLMTarget(name="primary", client=client, model=chat.model, timeout=15.0),
        LLMTarget(
            name="fallback",
            client=client_fallback,
            model=settings.llm_fallback_model,
            timeout=15.0,
        ),
    ]

    try:
        stream, first_chunk, actual_target, degraded = await call_with_stream_fallback(
            targets,
            [{"role": "user", "content": chat.prompt}],
            first_token_timeout=FIRST_TOKEN_TIMEOUT_SEC,
        )
        if degraded:
            logger.warning(
                "SSE degraded to fallback model=%s, trace_id=%s",
                actual_target.model,
                trace_id,
            )


        async with stream:
            stream_iter = stream.__aiter__()

            pending_chunk = first_chunk
            while True:
                if await request.is_disconnected():
                    logger.info("Client disconnected, trace_id=%s", trace_id)
                    break

                if pending_chunk is not None:
                    chunk = pending_chunk
                    pending_chunk = None
                else:
                    try:
                        chunk = await asyncio.wait_for(
                            stream_iter.__anext__(), timeout=CHUNK_TIMEOUT_SEC
                        )
                    except StopAsyncIteration:
                        break

                if not chunk.choices:
                    continue


                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if reasoning:
                    payload = json.dumps(
                        {"type": "reasoning", "content": reasoning}, ensure_ascii=False
                    )
                    yield f"data: {payload}\n\n"

                if delta.content:
                    payload = json.dumps(
                        {"type": "content", "content": delta.content}, ensure_ascii=False
                    )
                    yield f"data: {payload}\n\n"

        yield "data: [DONE]\n\n"

    except asyncio.CancelledError:
        # 客户端强断引发协程取消：记录日志后必须 re-raise，严禁吞掉 CancelledError！
        logger.info("SSE generator cancelled, trace_id=%s", trace_id)
        raise
    except (TimeoutError, openai.APITimeoutError):
        logger.warning("Upstream LLM timeout, trace_id=%s model=%s", trace_id, chat.model)
        yield format_sse_error(
            error_code="UPSTREAM_TIMEOUT",
            message="模型响应超时，请稍后重试或切换更快的模型",
            trace_id=trace_id,
            retryable=True,
        )
    except openai.RateLimitError:
        logger.warning("Upstream rate limited, trace_id=%s", trace_id)
        yield format_sse_error(
            error_code="RATE_LIMITED",
            message="请求过于频繁，请稍后重试",
            trace_id=trace_id,
            retryable=True,
        )
    except openai.APIStatusError as exc:
        logger.error("Upstream status=%s, trace_id=%s", exc.status_code, trace_id)
        yield format_sse_error(
            error_code="UPSTREAM_ERROR",
            message="上游模型服务异常，请稍后重试",
            trace_id=trace_id,
            retryable=exc.status_code >= 500,
        )
    except Exception:
        # 完整堆栈只记服务端日志，前端绝不暴露 str(e)
        logger.exception("Unexpected SSE error, trace_id=%s", trace_id)
        yield format_sse_error(
            error_code="INTERNAL_ERROR",
            message="服务内部异常，请提供 Trace-ID 联系管理员",
            trace_id=trace_id,
            retryable=False,
        )

