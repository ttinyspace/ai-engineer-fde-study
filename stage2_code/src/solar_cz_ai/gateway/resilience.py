import asyncio
import logging

import openai
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

logger = logging.getLogger(__name__)
def is_retryable_llm_error(exc:BaseException):
    """
    判断什么异常值得重试
    """

    #asyncio.CancelledError 协程断连  用户停止或者断开连接
    if isinstance(exc, asyncio.CancelledError):
        return False
    #各种api超时 连接超时
    if isinstance(exc, (TimeoutError, openai.APITimeoutError,openai.APIConnectionError)):
        return True
    #429 上游限流
    if isinstance(exc, openai.RateLimitError):
        return True
    #服务器错误
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    return False


@retry(
    retry=retry_if_exception(is_retryable_llm_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(multiplier=0.5, max=4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def call_llm_with_retry(
        client: openai.AsyncOpenAI,
        *,
        model:str,
        messages:list[dict[str,str]],
        timeout:float=15.0,  # noqa: ASYNC109 - passed directly to OpenAI SDK request timeout
):
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        timeout=timeout,
    )
    return resp.choices[0].message.content or ""