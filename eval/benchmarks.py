"""Offline micro-benchmarks behind the decisions in EXPERIMENTS.md.

All external calls are replaced by sleeps of a fixed, stated duration (SIMULATED latency). The numbers show how the
code's concurrency/caching behaves, not how fast Bedrock or Pinecone are.

Usage: python eval/benchmarks.py [--embed-ms 40] [--chunks 64]
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NTK_ENV_FILE", str(ROOT / "eval" / "no-env-file"))


def timed(fn, repeat: int = 3) -> float:
    runs = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(runs), 1)


def bench_ingest(embed_ms: float, n_chunks: int) -> dict:
    from app.aws import embed_many

    def fake_embed(text):
        time.sleep(embed_ms / 1000)
        return [0.0]

    texts = [f"chunk {i}" for i in range(n_chunks)]
    return {f"workers={w}": timed(lambda w=w: embed_many(texts, workers=w, embed_fn=fake_embed)) for w in (1, 4, 8, 16)}


def bench_cache(embed_ms: float) -> dict:
    from app import aws

    questions = [json.loads(x)["question"] for x in (ROOT / "eval" / "rag_eval.jsonl").read_text().splitlines() if x]
    calls = []

    def fake_embed_text(text):
        calls.append(text)
        time.sleep(embed_ms / 1000)
        return [0.0]

    aws.embed_text = fake_embed_text
    workload = questions * 3

    def run(maxsize: int) -> tuple[int, float]:
        from app.cache import TTLCache

        calls.clear()
        aws._query_cache = TTLCache(maxsize, 3600)
        start = time.perf_counter()
        for q in workload:
            aws.embed_query(q)
        return len(calls), round((time.perf_counter() - start) * 1000, 1)

    no_cache_calls, no_cache_ms = run(0)
    cache_calls, cache_ms = run(1024)
    return {
        "queries": len(workload),
        "unique": len(set(questions)),
        "embed_calls_without_cache": no_cache_calls,
        "total_ms_without_cache": no_cache_ms,
        "embed_calls_with_cache": cache_calls,
        "total_ms_with_cache": cache_ms,
    }


def bench_history_overlap(search_ms: float, history_ms: float) -> dict:
    from app.auth import Principal
    from app.graph import Pipeline, Services
    from app.guardrails import check_input, check_output

    def sleep_then(ms, value):
        def fn(*_a):
            time.sleep(ms / 1000)
            return value

        return fn

    hit = {"id": "d:1:0", "score": 0.9, "metadata": {"document_id": "d", "text": "x", "title": "t", "page": 1}}
    svc = Services(
        embed=lambda q: [0.0],
        search=sleep_then(search_ms, [hit]),
        judge=lambda q, p: set(),
        rewrite=lambda q, h, prev: q,
        generate=lambda q, p, h: "ok [S1]",
        generate_stream=lambda q, p, h: iter(["ok"]),
        input_guard=check_input,
        output_guard=check_output,
    )
    pipe = Pipeline(svc)
    p = Principal("u", "t", ("g",))
    load = sleep_then(history_ms, [])
    pipe.run(p, "warm up question")

    def sequential():
        load()
        pipe.run(p, "What is the leave policy?")

    def overlapped():
        pipe.run(p, "What is the leave policy?", load_history=load)

    return {"sequential_ms": timed(sequential, 5), "overlapped_ms": timed(overlapped, 5)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-ms", type=float, default=40.0)
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--search-ms", type=float, default=60.0)
    parser.add_argument("--history-ms", type=float, default=40.0)
    args = parser.parse_args()
    results = {
        "simulated_latency": {"embed_ms": args.embed_ms, "search_ms": args.search_ms, "history_ms": args.history_ms},
        "ingest_embed_chunks": {"chunks": args.chunks, "median_ms": bench_ingest(args.embed_ms, args.chunks)},
        "query_embedding_cache": bench_cache(args.embed_ms),
        "history_fetch_overlap": bench_history_overlap(args.search_ms, args.history_ms),
    }
    out = ROOT / "eval" / "results" / "benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
