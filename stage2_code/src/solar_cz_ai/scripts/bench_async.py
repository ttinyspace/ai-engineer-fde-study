"""Standalone async vs blocking benchmark client for Solar-CZ AI Hub."""

import argparse
import asyncio
import time
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class BenchScenario:
    name: str
    path: str
    concurrency: int
    total_requests: int
    delay_sec: float


@dataclass(frozen=True)
class BenchResult:
    name: str
    concurrency: int
    total_elapsed_s: float
    p50_ms: float
    p95_ms: float
    healthz_max_ms: float
    success_count: int
    fail_count: int
    rps: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(int(round((len(sorted_values) - 1) * pct)), len(sorted_values) - 1)
    return sorted_values[idx]


async def _probe_healthz(
    client: httpx.AsyncClient,
    stop_event: asyncio.Event,
    latencies_ms: list[float],
    interval_sec: float = 0.1,
) -> None:
    """Poll /healthz concurrently to detect event-loop starvation."""
    while not stop_event.is_set():
        t0 = time.perf_counter()
        try:
            resp = await client.get("/healthz", timeout=10.0)
            resp.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        await asyncio.sleep(interval_sec)


async def run_scenario(client: httpx.AsyncClient, scenario: BenchScenario) -> BenchResult:
    """Execute one load scenario while probing /healthz in the background."""
    semaphore = asyncio.Semaphore(scenario.concurrency)
    req_latencies_ms: list[float] = []
    healthz_latencies_ms: list[float] = []
    success_count = 0
    fail_count = 0

    stop_event = asyncio.Event()
    probe_task = asyncio.create_task(_probe_healthz(client, stop_event, healthz_latencies_ms))

    async def _one_request() -> None:
        nonlocal success_count, fail_count
        async with semaphore:
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    scenario.path,
                    json={"delay_sec": scenario.delay_sec},
                    timeout=30.0,
                )
                resp.raise_for_status()
                success_count += 1
            except Exception:
                fail_count += 1
            finally:
                req_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    try:
        await asyncio.gather(*(_one_request() for _ in range(scenario.total_requests)))
    finally:
        stop_event.set()
        await probe_task

    total_elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    sorted_reqs = sorted(req_latencies_ms)
    return BenchResult(
        name=scenario.name,
        concurrency=scenario.concurrency,
        total_elapsed_s=total_elapsed_s,
        p50_ms=_percentile(sorted_reqs, 0.50),
        p95_ms=_percentile(sorted_reqs, 0.95),
        healthz_max_ms=max(healthz_latencies_ms, default=0.0),
        success_count=success_count,
        fail_count=fail_count,
        rps=scenario.total_requests / total_elapsed_s,
    )


def format_markdown_table(results: list[BenchResult]) -> str:
    """Format benchmark results into a readable Markdown comparison table."""
    lines = [
        "| 场景名 | 并发度 | 总耗时(s) | 单请求 P50 / P95 (ms) | /healthz Max(ms) "
        "| 成功/失败 | 吞吐(req/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.concurrency} | {r.total_elapsed_s:.2f} | "
            f"{r.p50_ms:.1f} / {r.p95_ms:.1f} | {r.healthz_max_ms:.1f} | "
            f"{r.success_count}/{r.fail_count} | {r.rps:.2f} |"
        )
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark blocking vs async vs threadpool routes."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    scenarios = [
        BenchScenario(
            name="1. /blocking (同步阻塞反例)",
            path="/lab/async/blocking",
            concurrency=args.concurrency,
            total_requests=args.requests,
            delay_sec=args.delay,
        ),
        BenchScenario(
            name="2. /non-blocking (原生异步)",
            path="/lab/async/non-blocking",
            concurrency=args.concurrency,
            total_requests=args.requests,
            delay_sec=args.delay,
        ),
        BenchScenario(
            name="3. /threadpool (to_thread 卸载)",
            path="/lab/async/threadpool",
            concurrency=args.concurrency,
            total_requests=args.requests,
            delay_sec=args.delay,
        ),
    ]

    async with httpx.AsyncClient(base_url=args.base_url) as client:
        results: list[BenchResult] = []
        for scenario in scenarios:
            print(f"Running {scenario.name} ...")
            results.append(await run_scenario(client, scenario))

    print("\n" + format_markdown_table(results))


if __name__ == "__main__":
    asyncio.run(main())
