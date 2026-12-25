import logging

import openai
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from solar_cz_ai.core.config import get_settings
from solar_cz_ai.gateway.structured import parse_structured_output
from solar_cz_ai.schemas.diagnosis import FurnaceDiagnosisReport

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/diagnosis", tags=["diagnosis"])


class DiagnoseInput(BaseModel):
    report_text: str = Field(..., min_length=1, max_length=2000)


@router.post("/analyze", response_model=FurnaceDiagnosisReport)
async def analyze_furnace(request: Request, body: DiagnoseInput) -> FurnaceDiagnosisReport:
    client = request.app.state.openAI_client
    settings = get_settings()
    trace_id: str = getattr(request.state, "trace_id", "")
    system_prompt = (
        "你是光伏单晶硅拉晶工艺诊断专家，请严格依据现场汇报提取结构化诊断报告，"
        "原文未提及的信息必须填 UNKNOWN，严禁编造。"
    )
    try:
        return await parse_structured_output(
            client,
            model=settings.llm_primary_model,
            system_prompt=system_prompt,
            user_prompt=body.report_text,
            response_model=FurnaceDiagnosisReport,
        )
    except (TimeoutError, openai.APITimeoutError) as exc:
        logger.warning("Diagnosis timeout, trace_id=%s", trace_id)
        raise HTTPException(status_code=504, detail="模型响应超时，请稍后重试") from exc
    except (ValidationError, ValueError) as exc:
        logger.warning("Diagnosis validation error, trace_id=%s: %s", trace_id, exc)
        raise HTTPException(status_code=422, detail="结构化输出校验失败") from exc
    except openai.APIError as exc:
        logger.error("Diagnosis upstream error, trace_id=%s: %s", trace_id, type(exc).__name__)
        raise HTTPException(status_code=502, detail="上游模型服务异常") from exc