import asyncio


class B:
    async def __aenter__(self) -> "B":
        await asyncio.sleep(1)
        print("aenter")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await asyncio.sleep(1)
        print("aexit")


async def main() -> None:
    async with B():
        print("使用资源")


if __name__ == "__main__":
    asyncio.run(main())
