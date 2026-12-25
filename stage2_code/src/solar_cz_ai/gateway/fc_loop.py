import asyncio
import json
import logging
from typing import Any

import openai
from openai.types.chat import ChatCompletionMessageParam

from solar_cz_ai.gateway.toolpuls import ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_TOOL_TIMEOUT_SEC = 5.0


async def _execute_single_tool_safe(
    registry: ToolRegistry,
    *,
    tool_call_id: str,
    tool_name: str,
    raw_arguments: str,
    timeout_sec: float = DEFAULT_TOOL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """单工具安全执行包装器：独立超时控制 + 异常转 JSON 喂回模型 + 放行 CancelledError。"""
    try:
        output = await asyncio.wait_for(
            registry.execute(tool_name, raw_arguments),
            timeout=timeout_sec,
        )
        return {"tool_call_id": tool_call_id, "tool": tool_name, "content": output}

    except asyncio.CancelledError:
        raise

    except TimeoutError:
        logger.warning(
            "工具执行超时 (%.1fs): tool=%s args=%s",
            timeout_sec,
            tool_name,
            raw_arguments,
        )
        return {
            "tool_call_id": tool_call_id,
            "tool": tool_name,
            "content": json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"工具 '{tool_name}' 查询超时（超过 {timeout_sec} 秒），"
                        "请不要重复死等，直接基于其他已获取数据说明情况。"
                    ),
                },
                ensure_ascii=False,
            ),
        }

    except Exception as exc:
        logger.exception("工具内部执行失败: tool=%s", tool_name)
        return {
            "tool_call_id": tool_call_id,
            "tool": tool_name,
            "content": json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"工具 '{tool_name}' 执行失败 ({type(exc).__name__})，"
                        "请基于现有信息回答。"
                    ),
                },
                ensure_ascii=False,
            ),
        }


async def run_resilient_fc_loop(
    client: openai.AsyncOpenAI,
    *,
    model: str,
    user_prompt: str,
    registry: ToolRegistry,
    system_prompt: str = (
        "你是光伏单晶硅拉晶车间 AI 诊断助手。"
        "涉及实时指标或报警必须先调工具查询；若部分工具超时或失败，需如实告知用户缺少哪部分数据，严禁编造。"
    ),
    max_iterations: int = 5,
    tool_timeout_sec: float = DEFAULT_TOOL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """生产级原生 Function Calling 循环：并发工具执行 + 单工具隔离 + 步数熔断 + Token 统计。"""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tools = registry.openai_tools()
    trace_steps: list[dict[str, Any]] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0

    for step in range(1, max_iterations + 1):
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        if resp.usage:
            total_prompt_tokens += resp.usage.prompt_tokens
            total_completion_tokens += resp.usage.completion_tokens

        assistant_msg = resp.choices[0].message

        # 模型已收集齐信息、不再请求工具 -> 正常完成并返回
        if not assistant_msg.tool_calls:
            return {
                "answer": assistant_msg.content or "",
                "steps": trace_steps,
                "iterations": step,
                "degraded_by_max_iter": False,
                "usage": {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                },
            }

        # 先记录包含 tool_calls 的 assistant 消息（协议铁律 A）
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in assistant_msg.tool_calls
                ],
            }
        )

        # 同一轮的多个工具调用打包进 asyncio.gather 并发执行
        tasks = [
            _execute_single_tool_safe(
                registry,
                tool_call_id=tc.id,
                tool_name=tc.function.name,
                raw_arguments=tc.function.arguments,
                timeout_sec=tool_timeout_sec,
            )
            for tc in assistant_msg.tool_calls
        ]
        tool_results = await asyncio.gather(*tasks)

        for res in tool_results:
            trace_steps.append(
                {"step": step, "tool": res["tool"], "output_preview": res["content"][:160]}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": res["tool_call_id"],
                    "content": res["content"],
                }
            )

    # 跑满 max_iterations 轮后强制收尾，切 tool_choice="none" 产出最终答复
    logger.warning("工具调用达到最大轮次上限 (%d)，强制关闭工具进行最终汇总", max_iterations)
    messages.append(
        {
            "role": "user",
            "content": (
                "工具调用次数已达系统上限，请立即停止调用任何工具，"
                "仅根据目前已经拿到的信息总结回答，并说明哪些信息尚未查全。"
            ),
        }
    )
    final_resp = await client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=messages,
        tools=tools,
        tool_choice="none",
    )
    if final_resp.usage:
        total_prompt_tokens += final_resp.usage.prompt_tokens
        total_completion_tokens += final_resp.usage.completion_tokens

    return {
        "answer": final_resp.choices[0].message.content or "",
        "steps": trace_steps,
        "iterations": max_iterations + 1,
        "degraded_by_max_iter": True,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
        },
    }