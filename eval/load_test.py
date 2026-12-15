"""Small asyncio + httpx load generator against a running NeedToKnow server.

Usage:
  python eval/load_test.py --path /health --requests 500 --concurrency 50
  python eval/load_test.py --path /api/chat --token "$TOKEN" --requests 60 --concurrency 6
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1) if s else 0.0


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--path", default="/health")
    parser.add_argument("--token", default="")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()

    questions = [json.loads(x)["question"] for x in (ROOT / "eval" / "rag_eval.jsonl").read_text().splitlines() if x]
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    latencies, statuses = [], {}
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)

    async def worker(client: httpx.AsyncClient):
        while not queue.empty():
            queue.get_nowait()
            start = time.perf_counter()
            try:
                if args.path.startswith("/api/chat"):
                    r = await client.post(args.path, json={"question": random.choice(questions)})
                else:
                    r = await client.get(args.path)
                code = r.status_code
            except httpx.HTTPError as exc:
                code = type(exc).__name__
            latencies.append((time.perf_counter() - start) * 1000)
            statuses[code] = statuses.get(code, 0) + 1

    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.url, headers=headers, timeout=args.timeout, limits=limits) as client:
        start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(args.concurrency)))
        wall = time.perf_counter() - start

    print(f"target={args.url}{args.path} requests={args.requests} concurrency={args.concurrency}")
    print(f"  status codes      {statuses}")
    print(f"  throughput        {len(latencies) / wall:.1f} req/s")
    print(f"  latency p50/p95   {percentile(latencies, 0.5)} / {percentile(latencies, 0.95)} ms")
    print(f"  latency mean      {statistics.mean(latencies):.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
