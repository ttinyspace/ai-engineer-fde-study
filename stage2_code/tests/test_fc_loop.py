"""Unit tests for ToolRegistry validation and resilient native Function Calling loop."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from solar_cz_ai.gateway.fc_loop import run_resilient_fc_loop
from solar_cz_ai.gateway.toolpuls import SingleTool, ToolRegistry, build_default_registry


class EmptyArgs(BaseModel):
    pass


def _make_llm_response(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, str]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> SimpleNamespace:
    tc_objs = None
    if tool_calls:
        tc_objs = [
            SimpleNamespace(
                id=tc_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=args),
            )
            for tc_id, name, args in tool_calls
        ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tc_objs))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


async def test_registry_openai_tools_and_valid_execution() -> None:
    registry = build_default_registry()
    tools = registry.openai_tools()
    assert len(tools) == 2
    for t in tools:
        assert t["function"]["parameters"]["additionalProperties"] is False

    raw_result = await registry.execute(
        "get_furnace_realtime_metrics",
        '{"workshop_id": "W1", "furnace_code": "A018"}',
    )
    parsed = json.loads(raw_result)
    assert parsed["ok"] is True
    assert parsed["data"]["found"] is True
    assert parsed["data"]["metrics"]["pull_speed_mm_min"] == 1.22


async def test_registry_rejects_unknown_tool_and_invalid_args() -> None:
    registry = build_default_registry()

    unknown_res = json.loads(await registry.execute("drop_database", "{}"))
    assert unknown_res["ok"] is False
    assert "未知工具" in unknown_res["error"]

    bad_limit_res = json.loads(
        await registry.execute(
            "list_recent_alarms",
            '{"workshop_id": "W1", "furnace_code": "A018", "limit": 99}',
        )
    )
    assert bad_limit_res["ok"] is False
    assert "参数校验失败" in bad_limit_res["error"]

    bad_code_res = json.loads(
        await registry.execute(
            "get_furnace_realtime_metrics",
            '{"workshop_id": "W1", "furnace_code": "18号炉"}',
        )
    )
    assert bad_code_res["ok"] is False
    assert "参数校验失败" in bad_code_res["error"]


async def test_multi_step_fc_loop_furnace_then_alarms() -> None:
    registry = build_default_registry()
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_llm_response(
                tool_calls=[
                    (
                        "call_01",
                        "get_furnace_realtime_metrics",
                        '{"workshop_id": "W1", "furnace_code": "A018"}',
                    )
                ],
                prompt_tokens=120,
                completion_tokens=25,
            ),
            _make_llm_response(
                tool_calls=[
                    (
                        "call_02",
                        "list_recent_alarms",
                        '{"workshop_id": "W1", "furnace_code": "A018", "limit": 5}',
                    )
                ],
                prompt_tokens=260,
                completion_tokens=30,
            ),
            _make_llm_response(
                content="1车间A018炉拉速1.22 mm/min，液面晃动0.48mm，存在ALM_MELT_JITTER报警。",
                prompt_tokens=420,
                completion_tokens=45,
            ),
        ]
    )

    res = await run_resilient_fc_loop(
        client,
        model="mock-model",
        user_prompt="帮我看下 1 车间 A018 炉现在运行正不正常？有异常顺便查报警。",
        registry=registry,
    )

    assert "1.22" in res["answer"]
    assert res["iterations"] == 3
    assert len(res["steps"]) == 2
    assert res["steps"][0]["tool"] == "get_furnace_realtime_metrics"
    assert res["steps"][1]["tool"] == "list_recent_alarms"
    assert res["degraded_by_max_iter"] is False
    assert res["usage"] == {"prompt_tokens": 800, "completion_tokens": 100}


async def test_parallel_tools_and_timeout_isolation() -> None:
    registry = ToolRegistry()

    async def fast_a(_args: EmptyArgs) -> dict[str, str]:
        await asyncio.sleep(0.2)
        return {"val": "A_OK"}

    async def slow_tool(_args: EmptyArgs) -> dict[str, str]:
        await asyncio.sleep(1.0)
        return {"val": "NEVER_SEEN"}

    registry.register(
        SingleTool(name="fast_a", description="a", args_model=EmptyArgs, handler=fast_a)
    )
    registry.register(
        SingleTool(name="slow_tool", description="s", args_model=EmptyArgs, handler=slow_tool)
    )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_llm_response(
                tool_calls=[
                    ("tc_1", "fast_a", "{}"),
                    ("tc_2", "slow_tool", "{}"),
                ]
            ),
            _make_llm_response(content="fast_a 成功，slow_tool 已超时说明"),
        ]
    )

    t0 = time.perf_counter()
    res = await run_resilient_fc_loop(
        client,
        model="mock-model",
        user_prompt="对比测试",
        registry=registry,
        tool_timeout_sec=0.3,
    )
    elapsed = time.perf_counter() - t0

    assert res["answer"] == "fast_a 成功，slow_tool 已超时说明"
    assert elapsed < 0.5
    assert res["degraded_by_max_iter"] is False

    second_call_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
    tool_msgs = [m for m in second_call_messages if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["ok"] is True
    assert json.loads(tool_msgs[1]["content"])["ok"] is False
    assert "超时" in json.loads(tool_msgs[1]["content"])["error"]


async def test_cancelled_error_propagates_immediately() -> None:
    registry = ToolRegistry()

    async def cancel_tool(_args: EmptyArgs) -> dict[str, str]:
        raise asyncio.CancelledError()

    registry.register(
        SingleTool(name="cancel_tool", description="c", args_model=EmptyArgs, handler=cancel_tool)
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_make_llm_response(tool_calls=[("tc_1", "cancel_tool", "{}")])
    )

    with pytest.raises(asyncio.CancelledError):
        await run_resilient_fc_loop(
            client,
            model="mock-model",
            user_prompt="取消测试",
            registry=registry,
        )


async def test_max_iterations_forces_tool_choice_none() -> None:
    registry = ToolRegistry()

    async def fast_a(_args: EmptyArgs) -> dict[str, str]:
        return {"val": "loop"}

    registry.register(
        SingleTool(name="fast_a", description="a", args_model=EmptyArgs, handler=fast_a)
    )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_llm_response(tool_calls=[("tc_1", "fast_a", "{}")]),
            _make_llm_response(tool_calls=[("tc_2", "fast_a", "{}")]),
            _make_llm_response(content="已达上限，以上是汇总结论"),
        ]
    )

    res = await run_resilient_fc_loop(
        client,
        model="mock-model",
        user_prompt="死循环测试",
        registry=registry,
        max_iterations=2,
    )

    assert res["degraded_by_max_iter"] is True
    assert res["answer"] == "已达上限，以上是汇总结论"
    assert res["usage"]["prompt_tokens"] == 300
    last_kwargs = client.chat.completions.create.call_args_list[-1].kwargs
    assert last_kwargs["tool_choice"] == "none"
