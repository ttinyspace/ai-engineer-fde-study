import json
import logging

import openai
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


# [T: BaseModel] 是 Python 3.12+ 泛型函数写法：传入哪种 Pydantic 类，返回值就自动提示为哪种类的实例
async def parse_structured_output[T: BaseModel](
    client: openai.AsyncOpenAI,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
) -> T:
    """
    强约束结构化提取：
    1. 优先使用原生 client.chat.completions.parse()（strict JSON Schema 约束解码）
    2. 若当前模型/通道报 400 不支持 strict schema，自动降级为 json_object + Schema 提示
       + 报错自修复重试
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        # 路径 A：原生 strict 模式（注意：.parse 与 .create 调的是同一个 /v1/chat/completions 接口）
        completion = await client.chat.completions.parse(
            model=model,
            temperature=0.0,
            messages=messages,
            response_format=response_model,
        )
        msg = completion.choices[0].message

        # 关键检查 1：即便开了 strict 模式，如果内容触发安全策略拒答，模型会返回 refusal 而不是 JSON
        if msg.refusal:
            raise ValueError(f"模型触发安全策略拒绝结构化输出: {msg.refusal}")

        # 关键检查 2：正常情况下 SDK 已自动完成反序列化，msg.parsed 直接就是强类型实例
        if msg.parsed is None:
            raise ValueError("结构化输出解析返回 None")

        return msg.parsed

    except openai.BadRequestError as exc:
        # 路径 B：部分国产/中转模型不支持 strict json_schema 时，优雅回退到 json_object 模式
        logger.warning(
            "模型 %s 不支持原生 strict parse (%s)，降级为 json_object 自修复模式",
            model,
            exc,
        )
        schema_str = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        fallback_messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "你必须且只能输出一个严格符合以下 JSON Schema 定义的合法 JSON 对象：\n"
                    f"{schema_str}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        # 最多允许模型根据 Pydantic 报错自修复 1 次（总计 2 轮）
        for attempt in range(2):
            resp = await client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=fallback_messages,
                response_format={"type": "json_object"},
            )
            raw_json = resp.choices[0].message.content or "{}"
            try:
                # 用 Pydantic v2 直接对原始 JSON 字符串做严格反序列化与字段校验
                return response_model.model_validate_json(raw_json)
            except ValidationError as verr:
                if attempt == 1:
                    raise  # 自修复一次后依然不合规，直接抛出校验异常
                # 把“上轮模型错的 JSON”和“Pydantic 的精确报错”拼回对话历史，让它对照修正
                fallback_messages.append({"role": "assistant", "content": raw_json})
                fallback_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "你刚才输出的 JSON 未通过字段校验，"
                            "请严格对照以下错误信息修正并重新只输出 JSON：\n"
                            f"{verr}"
                        ),
                    }
                )

        raise RuntimeError("Unreachable") from exc