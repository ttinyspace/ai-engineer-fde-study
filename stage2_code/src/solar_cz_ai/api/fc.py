"""Function Calling API router for Solar-CZ AI Hub."""

import logging
from typing import Any

import openai
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from solar_cz_ai.core.config import get_settings
from solar_cz_ai.gateway.fc_loop import run_resilient_fc_loop
from solar_cz_ai.gateway.toolpuls import build_default_registry

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/fc", tags=["function-calling"])


class FCDiagnoseRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    model: str | None = Field(default=None, description="可选覆盖模型名，默认使用配置主模型")
    max_iterations: int = Field(default=5, ge=1, le=10)


@router.post("/diagnose")
async def fc_diagnose(request: Request, body: FCDiagnoseRequest) -> dict[str, Any]:
    client = request.app.state.openAI_client
    settings = get_settings()
    trace_id: str = getattr(request.state, "trace_id", "")
    target_model = body.model or settings.llm_primary_model

    try:
        return await run_resilient_fc_loop(
            client,
            model=target_model,
            user_prompt=body.prompt,
            registry=build_default_registry(),
            max_iterations=body.max_iterations,
        )
    except (TimeoutError, openai.APITimeoutError) as exc:
        logger.warning("FC diagnose timeout, trace_id=%s", trace_id)
        raise HTTPException(status_code=504, detail="模型响应超时，请稍后重试") from exc
    except openai.APIError as exc:
        logger.error("FC diagnose upstream error, trace_id=%s: %s", trace_id, type(exc).__name__)
        raise HTTPException(status_code=502, detail="上游模型服务异常") from exc
