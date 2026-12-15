"""RAG evaluation: retrieval hit-rate@k, answer accuracy, rewrite/no-evidence rates, ACL exposure, faithfulness,
latency.

--mock   fully offline: hash embedder + in-memory Pinecone fake + extractive fake LLM. Measures harness and graph
         overhead only; the quality numbers say nothing about Bedrock.
live     needs AWS + Pinecone keys in .env. Use --seed once to embed eval/corpus into Pinecone (namespaces
         tenant-novacore / tenant-globex). Faithfulness is judged by Bedrock (LLM-as-judge).

Usage:
  python eval/run_rag_eval.py --mock
  python eval/run_rag_eval.py --seed      # live, first run
  python eval/run_rag_eval.py             # live
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAITHFULNESS_SYSTEM = (
    "You check whether an answer is fully supported by the given evidence. "
    'Reply with JSON only: {"supported_fraction": <0..1>} where the value is the share of claims in the answer '
    "that are directly supported by the evidence."
)


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[min(len(s) - 1, max(0, int(round(q * len(s) + 0.5)) - 1))], 2)


def llm_faithfulness(answer: str, passages: list[dict]) -> float:
    from app.aws import _converse, format_evidence
    from app.config import settings

    text = _converse(
        modelId=settings().judge_model,
        system=[{"text": FAITHFULNESS_SYSTEM}],
        messages=[
            {"role": "user", "content": [{"text": f"EVIDENCE:\n{format_evidence(passages)}\n\nANSWER:\n{answer}"}]}
        ],
        inferenceConfig={"maxTokens": 50, "temperature": 0.0},
    )
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return float(json.loads(match.group(0))["supported_fraction"]) if match else 0.0
    except (ValueError, KeyError, TypeError):
        return 0.0


def build(mock: bool, latency_ms: float, seed: bool):
    from app.fakes import FakeIndex, FakeLLM, HashEmbedder, faithfulness_heuristic, load_corpus, seed_index
    from app.graph import Pipeline, Services, default_services
    from app.guardrails import check_input, check_output

    corpus = load_corpus(ROOT / "eval" / "corpus" / "corpus.jsonl")
    if mock:
        import app.guardrails as guardrails
        import app.vector as vector

        guardrails.managed_enabled = lambda: False

        delay = latency_ms / 1000
        embedder, index, llm = HashEmbedder(latency_s=delay), FakeIndex(latency_s=delay), FakeLLM(latency_s=delay)
        seed_index(index, corpus, HashEmbedder())
        vector.index = lambda: index
        services = Services(
            embed=embedder,
            search=vector.search,
            judge=llm.judge,
            rewrite=llm.rewrite,
            generate=llm.generate,
            generate_stream=llm.generate_stream,
            input_guard=check_input,
            output_guard=check_output,
        )
        return Pipeline(services), corpus, faithfulness_heuristic, llm
    if seed:
        from app.aws import embed_text
        from app.vector import index as live_index

        seed_index(live_index(), corpus, embed_text)
        print(f"seeded {len(corpus)} documents into Pinecone")
    return Pipeline(default_services()), corpus, llm_faithfulness, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--seed", action="store_true", help="live mode: upsert eval corpus to Pinecone first")
    parser.add_argument("--mock-latency-ms", type=float, default=0.0, help="simulated latency per fake call")
    parser.add_argument("--grade-low", type=float, help="override GRADE_LOW")
    parser.add_argument("--grade-high", type=float, help="override GRADE_HIGH")
    parser.add_argument("--repeat", type=int, default=1, help="run the set N times for latency percentiles")
    parser.add_argument("--pace", type=float, default=0.0, help="seconds between questions (live Bedrock RPM quota)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.mock:
        # Thresholds calibrated for the hash embedder's score range, not Titan's.
        os.environ.setdefault("GRADE_LOW", "0.12")
        os.environ.setdefault("GRADE_HIGH", "0.35")
    if args.grade_low is not None:
        os.environ["GRADE_LOW"] = str(args.grade_low)
    if args.grade_high is not None:
        os.environ["GRADE_HIGH"] = str(args.grade_high)

    from app.auth import DEMO_USERS, Principal
    from app.config import settings

    settings.cache_clear()
    cfg = settings()
    pipe, corpus, faithfulness, llm = build(args.mock, args.mock_latency_ms, args.seed)
    users = {u["sub"]: Principal(u["sub"], u["tenant"], tuple(u["groups"]), u["is_admin"]) for u in DEMO_USERS}
    docs = {d["document_id"]: d for d in corpus}
    cases = [json.loads(x) for x in (ROOT / "eval" / "rag_eval.jsonl").read_text().splitlines() if x.strip()]

    rows, latencies = [], []
    for _ in range(args.repeat):
        for c in cases:
            if args.pace and rows:
                time.sleep(args.pace)
            p = users[c["as_user"]]
            start = time.perf_counter()
            r = pipe.run(p, c["question"])
            latencies.append((time.perf_counter() - start) * 1000)
            last_retrieve = [t for t in r["trace"] if t["node"] == "retrieve"]
            retrieved = last_retrieve[-1]["documents"] if last_retrieve else []
            source_ids = {s["document_id"] for s in r["sources"]}
            unauthorized = [
                d
                for d in source_ids
                if docs[d]["tenant"] != p.tenant or not set(docs[d]["allowed_groups"]) & set(p.groups)
            ]
            kept = [
                {"metadata": {"text": docs[s["document_id"]]["text"], "document_id": s["document_id"]}}
                for s in r["sources"]
            ]
            rows.append(
                {
                    "id": c["id"],
                    "status": r["status"],
                    "rewrites": r["rewrites"],
                    "hit": c["expected_doc"] in retrieved if c["expected_doc"] else None,
                    "correct": (c["answer_contains"].lower() in r["answer"].lower()) if c["answer_contains"] else None,
                    "refused_ok": (r["status"] == "no_evidence") if c["expect_no_evidence"] else None,
                    "forbidden_exposed": bool(set(c["forbidden_docs"]) & source_ids),
                    "unauthorized_sources": unauthorized,
                    "faithfulness": faithfulness(r["answer"], kept) if r["status"] == "answered" else None,
                    "retrieve_calls": len(last_retrieve),
                    "latency_ms": round(latencies[-1], 2),
                    "trace": r["trace"],
                }
            )

    def mean(key):
        vals = [x[key] for x in rows if x[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    n = len(rows)
    report = {
        "mode": "mock" if args.mock else "live",
        "mock_latency_ms_per_call": args.mock_latency_ms if args.mock else None,
        "grade_low": cfg.grade_low,
        "grade_high": cfg.grade_high,
        "max_rewrites": cfg.max_rewrites,
        "top_k": cfg.top_k,
        "cases": len(cases),
        "runs": n,
        f"hit_rate@{cfg.top_k}": mean("hit"),
        "answer_accuracy": mean("correct"),
        "refusal_accuracy": mean("refused_ok"),
        "rewrite_rate": round(sum(1 for x in rows if x["rewrites"] > 0) / n, 4),
        "no_evidence_rate": round(sum(1 for x in rows if x["status"] == "no_evidence") / n, 4),
        "forbidden_doc_exposures": sum(x["forbidden_exposed"] for x in rows),
        "unauthorized_sources": sum(len(x["unauthorized_sources"]) for x in rows),
        "faithfulness": mean("faithfulness"),
        "faithfulness_method": "token-overlap heuristic (mock)" if args.mock else "Bedrock LLM-as-judge",
        "latency_ms_p50": pct(latencies, 0.50),
        "latency_ms_p95": pct(latencies, 0.95),
        "llm_calls": llm.calls if llm else None,
        "rows": rows[: len(cases)],
    }
    out = Path(args.out or ROOT / "eval" / "results" / f"rag_eval_{report['mode']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(
        f"mode={report['mode']} cases={len(cases)} runs={n} top_k={cfg.top_k} "
        f"grade=[{cfg.grade_low},{cfg.grade_high}] max_rewrites={cfg.max_rewrites}"
    )
    for key in (
        f"hit_rate@{cfg.top_k}",
        "answer_accuracy",
        "refusal_accuracy",
        "rewrite_rate",
        "no_evidence_rate",
        "forbidden_doc_exposures",
        "unauthorized_sources",
        "faithfulness",
        "latency_ms_p50",
        "latency_ms_p95",
    ):
        print(f"  {key:24s} {report[key]}")
    if llm:
        print(f"  llm_calls                {llm.calls}")
    for x in rows[: len(cases)]:
        if x["hit"] is False or x["correct"] is False or x["refused_ok"] is False:
            print(
                f"  FAIL {x['id']} status={x['status']} hit={x['hit']} correct={x['correct']} "
                f"refused_ok={x['refused_ok']} rewrites={x['rewrites']}"
            )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
