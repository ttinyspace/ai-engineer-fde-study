"""Unit tests for retry, fallback, SSE stream cleanup, structured output, and Pydantic config."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from pydantic import ValidationError

from solar_cz_ai.core.config import Settings
from solar_cz_ai.gateway.fall_back import (
    LLMTarget,
    call_with_fallback,
    call_with_stream_fallback,
)
from solar_cz_ai.gateway.resilience import call_llm_with_retry
from solar_cz_ai.gateway.structured import parse_structured_output
from solar_cz_ai.schemas.ChatRequest import ChatRequest
from solar_cz_ai.schemas.diagnosis import FurnaceDiagnosisReport


def _make_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def _make_rate_limit_error() -> openai.RateLimitError:
    return openai.RateLimitError(
        message="rate limit exceeded",
        response=_make_response(429),
        body=None,
    )


def _make_server_error(status_code: int = 500) -> openai.InternalServerError:
    return openai.InternalServerError(
        message="upstream server error",
        response=_make_response(status_code),
        body=None,
    )


def _make_bad_request_error() -> openai.BadRequestError:
    return openai.BadRequestError(
        message="invalid schema or bad request",
        response=_make_response(400),
        body=None,
    )


def _make_completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_parsed_completion(parsed: object, refusal: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, refusal=refusal))]
    )


async def test_retry_succeeds_after_429_and_500(monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch tenacity sleep so exponential backoff executes instantaneously in unit tests.
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    mock_create = AsyncMock(
        side_effect=[
            _make_rate_limit_error(),
            _make_server_error(500),
            _make_completion("ok after retry"),
        ]
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    result = await call_llm_with_retry(
        client,
        model="primary-model",
        messages=[{"role": "user", "content": "ping"}],
        timeout=5.0,
    )

    assert result == "ok after retry"
    assert mock_create.await_count == 3


async def test_retry_does_not_retry_bad_request_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    mock_create = AsyncMock(side_effect=_make_bad_request_error())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    with pytest.raises(openai.BadRequestError):
        await call_llm_with_retry(
            client,
            model="primary-model",
            messages=[{"role": "user", "content": "ping"}],
        )

    assert mock_create.await_count == 1


async def test_retry_does_not_retry_cancelled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    mock_create = AsyncMock(side_effect=asyncio.CancelledError())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    with pytest.raises(asyncio.CancelledError):
        await call_llm_with_retry(
            client,
            model="primary-model",
            messages=[{"role": "user", "content": "ping"}],
        )

    assert mock_create.await_count == 1


async def test_call_with_fallback_switches_to_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    primary_create = AsyncMock(side_effect=TimeoutError("primary timed out"))
    backup_create = AsyncMock(return_value=_make_completion("backup ok"))
    primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=primary_create))
    )
    backup_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=backup_create))
    )

    targets = [
        LLMTarget(name="primary", client=primary_client, model="primary-model", timeout=1.0),
        LLMTarget(name="backup", client=backup_client, model="backup-model", timeout=1.0),
    ]
    res = await call_with_fallback(targets, [{"role": "user", "content": "hello"}])

    assert res.content == "backup ok"
    assert res.actual_model == "backup-model"
    assert res.degraded is True
    assert res.failed_models == ["primary-model"]
    assert primary_create.await_count == 3  # 3 retry attempts before fallback
    assert backup_create.await_count == 1


async def test_call_with_fallback_does_not_fallback_on_400() -> None:
    primary_create = AsyncMock(side_effect=_make_bad_request_error())
    backup_create = AsyncMock(return_value=_make_completion("should not run"))
    primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=primary_create))
    )
    backup_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=backup_create))
    )

    targets = [
        LLMTarget(name="primary", client=primary_client, model="primary-model"),
        LLMTarget(name="backup", client=backup_client, model="backup-model"),
    ]
    with pytest.raises(openai.BadRequestError):
        await call_with_fallback(targets, [{"role": "user", "content": "bad input"}])

    assert backup_create.await_count == 0


async def test_stream_fallback_closes_leaked_stream_and_switches() -> None:
    # Primary stream opens, then raises TimeoutError on first __anext__().
    primary_iter = MagicMock()
    primary_iter.__anext__ = AsyncMock(side_effect=TimeoutError("first token hang"))
    primary_stream = MagicMock()
    primary_stream.__aiter__ = MagicMock(return_value=primary_iter)
    primary_stream.close = AsyncMock()

    first_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="你好", reasoning_content=None))]
    )
    backup_iter = MagicMock()
    backup_iter.__anext__ = AsyncMock(return_value=first_chunk)
    backup_stream = MagicMock()
    backup_stream.__aiter__ = MagicMock(return_value=backup_iter)
    backup_stream.close = AsyncMock()

    primary_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=primary_stream)))
    )
    backup_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=backup_stream)))
    )

    targets = [
        LLMTarget(name="primary", client=primary_client, model="primary-model", timeout=1.0),
        LLMTarget(name="backup", client=backup_client, model="backup-model", timeout=1.0),
    ]
    stream, chunk, actual_target, degraded = await call_with_stream_fallback(
        targets,
        [{"role": "user", "content": "hi"}],
        first_token_timeout=1.0,
    )

    assert primary_stream.close.await_count == 1
    assert stream is backup_stream
    assert chunk is first_chunk
    assert actual_target.model == "backup-model"
    assert degraded is True


async def test_structured_output_primary_parse_success() -> None:
    expected = FurnaceDiagnosisReport(
        workshop_id="W1",
        furnace_code="A018",
        severity="HIGH",
        analysis_reasoning="热场老化导致热对流波动",
        recommended_actions=["检查保温筒", "提交主管评估"],
        need_human_approval=True,
    )
    mock_parse = AsyncMock(return_value=_make_parsed_completion(expected))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=mock_parse)))

    result = await parse_structured_output(
        client,
        model="gpt-5.4",
        system_prompt="诊断专家",
        user_prompt="1车间A018液面晃动",
        response_model=FurnaceDiagnosisReport,
    )

    assert result == expected
    assert mock_parse.await_count == 1


async def test_structured_output_fallback_json_object_self_repair() -> None:
    valid_json = (
        '{"workshop_id": "UNKNOWN", "furnace_code": "A018", "severity": "HIGH", '
        '"analysis_reasoning": "热场老化", "recommended_actions": ["巡检"], '
        '"need_human_approval": false}'
    )
    mock_parse = AsyncMock(side_effect=_make_bad_request_error())
    mock_create = AsyncMock(
        side_effect=[
            # 1st attempt: missing required fields -> triggers ValidationError self-repair
            _make_completion('{"workshop_id": "UNKNOWN"}'),
            # 2nd attempt: repaired valid JSON
            _make_completion(valid_json),
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=mock_parse, create=mock_create))
    )

    result = await parse_structured_output(
        client,
        model="deepseek-chat",
        system_prompt="诊断专家",
        user_prompt="A018炉液面晃动",
        response_model=FurnaceDiagnosisReport,
    )

    assert isinstance(result, FurnaceDiagnosisReport)
    assert result.workshop_id == "UNKNOWN"
    assert result.furnace_code == "A018"
    assert result.need_human_approval is False
    assert mock_create.await_count == 2


def test_diagnosis_schema_forbids_extra_fields_and_invalid_enum() -> None:
    with pytest.raises(ValidationError):
        FurnaceDiagnosisReport.model_validate_json(
            '{"workshop_id": "W1", "furnace_code": "A018", "severity": "HIGH", '
            '"analysis_reasoning": "ok", "recommended_actions": ["check"], '
            '"need_human_approval": false, "unexpected_field": 123}'
        )

    with pytest.raises(ValidationError):
        FurnaceDiagnosisReport.model_validate_json(
            '{"workshop_id": "W1", "furnace_code": "A018", "severity": "EXTREME", '
            '"analysis_reasoning": "ok", "recommended_actions": ["check"], '
            '"need_human_approval": false}'
        )


def test_chat_request_rejects_blank_prompt_and_unknown_model() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(prompt="   ")

    with pytest.raises(ValidationError):
        ChatRequest(prompt="你好", model="unknown-model-999")


def test_settings_prod_fail_fast_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        Settings(app_env="prod", llm_primary_api_key="dev-placeholder-key")

    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("LLM_PRIMARY_API_KEY", "sk-real-prod-key")
    prod_settings = Settings()
    assert prod_settings.app_env == "prod"
    assert prod_settings.llm_primary_api_key.get_secret_value() == "sk-real-prod-key"
