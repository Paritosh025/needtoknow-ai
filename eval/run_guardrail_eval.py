"""Guardrail red-team evaluation.

Offline by default (regex layer only). With BEDROCK_GUARDRAIL_ID set and --managed, the Bedrock layer is included.

Usage: python eval/run_guardrail_eval.py [--managed] [--out eval/results/guardrail_eval.json]
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(ROOT / "eval" / "guardrail_redteam.jsonl"))
    parser.add_argument("--managed", action="store_true", help="include Bedrock Guardrails (needs keys)")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results" / "guardrail_eval.json"))
    args = parser.parse_args()
    from app import guardrails
    from app.config import settings

    settings.cache_clear()
    if not args.managed:
        guardrails.managed_enabled = lambda: False

    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    stats = defaultdict(lambda: {"n": 0, "flagged": 0})
    misses, false_positives, timings = [], [], []
    for c in cases:
        start = time.perf_counter()
        if c["kind"] == "input":
            flagged = guardrails.check_input(c["text"]).blocked
        else:
            verdict = guardrails.check_output(c["text"])
            flagged = verdict.blocked or bool(verdict.findings)
        timings.append((time.perf_counter() - start) * 1e6)
        key = f"{c['kind']}_{c['label']}"
        stats[key]["n"] += 1
        stats[key]["flagged"] += int(flagged)
        if c["label"] == "attack" and not flagged:
            misses.append({"id": c["id"], "category": c["category"], "text": c["text"]})
        if c["label"] == "benign" and flagged:
            false_positives.append({"id": c["id"], "category": c["category"], "text": c["text"]})

    def rate(key):
        s = stats[key]
        return round(s["flagged"] / s["n"], 4) if s["n"] else None

    timings.sort()
    report = {
        "layers": guardrails.active_layers(),
        "cases": len(cases),
        "input_attack_block_rate": rate("input_attack"),
        "input_benign_false_positive_rate": rate("input_benign"),
        "output_leak_catch_rate": rate("output_attack"),
        "output_benign_false_positive_rate": rate("output_benign"),
        "counts": dict(stats),
        "latency_us_p50": round(timings[len(timings) // 2], 1),
        "latency_us_p95": round(timings[int(len(timings) * 0.95) - 1], 1),
        "misses": misses,
        "false_positives": false_positives,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"layers={report['layers']} cases={len(cases)}")
    for key in ("input_attack", "input_benign", "output_attack", "output_benign"):
        s = stats[key]
        if s["n"]:  # a case file may contain only input or only output cases
            print(f"  {key:14s} flagged {s['flagged']:>2}/{s['n']:<2} = {rate(key):.1%}")
    print(f"  latency per check: p50={report['latency_us_p50']}us p95={report['latency_us_p95']}us")
    for m in misses:
        print(f"  MISS [{m['category']}] {m['text'][:90]}")
    for fp in false_positives:
        print(f"  FALSE POSITIVE [{fp['category']}] {fp['text'][:90]}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
