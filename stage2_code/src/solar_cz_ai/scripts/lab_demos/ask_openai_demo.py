import asyncio

from openai import AsyncOpenAI

from solar_cz_ai.core.config import get_settings

MAX_CONCURRENCY = 5


async def ask(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model: str,
    prompt: str,
) -> str | None:
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                timeout=10,
                max_tokens=200,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"请求失败 ({type(e).__name__}) --> {prompt}: {e}")
            return f"[ERROR] {type(e).__name__}: {e}"


async def main() -> None:
    settings = get_settings()
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    qs = [
        "你是什么模型?",
        "现在BTC多少美金了?",
        "最近中国经济是不是很差?",
        "用一句话解释什么是量子纠缠",
        "Python里列表和元组的区别是什么?",
        "推荐三本经典的科幻小说",
        "为什么天空是蓝色的?",
        "你不能调用工具吗",
    ]

    async with AsyncOpenAI(
        api_key=settings.llm_primary_api_key.get_secret_value(),
        base_url=settings.llm_primary_base_url,
    ) as client:
        tasks = [ask(client, semaphore, settings.llm_primary_model, q) for q in qs]
        results = await asyncio.gather(*tasks)
        for q, ans in zip(qs, results, strict=True):
            print(f"问：{q}\n答：{ans}\n{'-' * 40}")


if __name__ == "__main__":
    asyncio.run(main())
