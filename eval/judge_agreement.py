"""How far can the LLM judge be trusted? Compare its faithfulness scores with a human's labels.

export  runs every eval question through the pipeline, keeps the answered ones, and also makes a few deliberately
        broken copies (one number changed, or an unsupported sentence added). The judge scores every item. The
        human gets a shuffled sheet WITHOUT the judge scores or the "broken" flag (blind labelling); the scores
        go to a separate key file.
score   reads the filled sheet and the key, and reports agreement, Cohen's kappa, the confusion table, and how
        many broken answers the judge and the human each caught.

Label rule: human_label = 1 if every claim in the answer is supported by the evidence, else 0.

Usage:
  python eval/judge_agreement.py export            # live (Bedrock + Pinecone, keys in .env)
  python eval/judge_agreement.py export --mock     # offline dry run with the fakes
  python eval/judge_agreement.py score
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

LABELS = ROOT / "eval" / "judge_labels.csv"
KEY = ROOT / "eval" / "results" / "judge_key.json"
REPORT = ROOT / "eval" / "results" / "judge_agreement.json"
FIELDS = ["item", "question", "evidence", "answer", "human_label", "notes"]
UNSUPPORTED = " This rule also applies to all contractors and interns."
_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?")


def perturb(answer: str) -> str:
    """Make a plausible but unfaithful copy: change the first number, or add an unsupported claim."""
    text = re.sub(r"\[S\d+\]", lambda m: "\0" * len(m.group(0)), answer)  # hide citations like [S1]
    m = _NUMBER.search(text)
    if not m:
        return answer + UNSUPPORTED
    old = m.group(0)
    new = str(int(float(old.replace(",", "."))) + 7)
    return answer[: m.start()] + new + answer[m.end() :]


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    if len(a) != len(b) or not a:
        raise ValueError("need two label lists of the same non-zero length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _label(value: str) -> int:
    v = str(value).strip().lower()
    if v in {"1", "yes", "y", "true"}:
        return 1
    if v in {"0", "no", "n", "false"}:
        return 0
    raise ValueError(f"label must be 1 or 0, got {value!r}")


def score(labels: list[dict], key: dict, threshold: float = 0.8) -> dict:
    human, judge, broken = [], [], []
    for row in labels:
        if not str(row.get("human_label", "")).strip():
            raise ValueError(f"item {row['item']} has no human_label yet")
        k = key[row["item"]]
        human.append(_label(row["human_label"]))
        judge.append(int(float(k["judge_score"]) >= threshold))
        broken.append(bool(k["perturbed"]))
    pairs = list(zip(judge, human, strict=True))
    n_broken = sum(broken)
    kappa = cohen_kappa(judge, human)
    return {
        "n": len(pairs),
        "threshold": threshold,
        "agreement": round(sum(j == h for j, h in pairs) / len(pairs), 4),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "confusion": {
            "both_ok": sum(j == 1 and h == 1 for j, h in pairs),
            "both_bad": sum(j == 0 and h == 0 for j, h in pairs),
            "judge_ok_human_bad": sum(j == 1 and h == 0 for j, h in pairs),
            "judge_bad_human_ok": sum(j == 0 and h == 1 for j, h in pairs),
        },
        "perturbed_caught_by_judge": f"{sum(1 for j, b in zip(judge, broken, strict=True) if b and j == 0)}/{n_broken}",
        "perturbed_caught_by_human": f"{sum(1 for h, b in zip(human, broken, strict=True) if b and h == 0)}/{n_broken}",
    }


def export(mock: bool, labels_path: Path, key_path: Path, n_perturbed: int = 8, seed: int = 7, pace: float = 0.0):
    if mock:  # same thresholds run_rag_eval.py uses for the hash embedder
        os.environ.setdefault("GRADE_LOW", "0.12")
        os.environ.setdefault("GRADE_HIGH", "0.35")
    import run_rag_eval

    from app.auth import DEMO_USERS, Principal
    from app.aws import format_evidence
    from app.config import settings

    settings.cache_clear()
    pipe, corpus, judge, _ = run_rag_eval.build(mock, 0.0, False)
    users = {u["sub"]: Principal(u["sub"], u["tenant"], tuple(u["groups"]), u["is_admin"]) for u in DEMO_USERS}
    docs = {d["document_id"]: d for d in corpus}
    cases = [json.loads(x) for x in (ROOT / "eval" / "rag_eval.jsonl").read_text().splitlines() if x.strip()]

    answered = []
    for i, c in enumerate(cases):
        if pace and i:
            time.sleep(pace)
        r = pipe.run(users[c["as_user"]], c["question"])
        if r["status"] != "answered":
            continue
        kept = [
            {
                "metadata": {
                    "text": docs[s["document_id"]]["text"],
                    "document_id": s["document_id"],
                    "title": docs[s["document_id"]].get("title", "Document"),
                }
            }
            for s in r["sources"]
        ]
        answered.append({"case_id": c["id"], "question": c["question"], "answer": r["answer"], "kept": kept})

    rng = random.Random(seed)
    items = [dict(a, perturbed=False) for a in answered]
    for a in rng.sample(answered, min(n_perturbed, len(answered))):
        items.append(dict(a, answer=perturb(a["answer"]), perturbed=True))
    for it in items:
        it["judge_score"] = round(float(judge(it["answer"], it["kept"])), 4)
        if pace and not mock:
            time.sleep(pace)
    rng.shuffle(items)

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key = {}
    with labels_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, it in enumerate(items, 1):
            item = f"A{i:02d}"
            w.writerow(
                {
                    "item": item,
                    "question": it["question"],
                    "evidence": format_evidence(it["kept"]),
                    "answer": it["answer"],
                    "human_label": "",
                    "notes": "",
                }
            )
            key[item] = {"case_id": it["case_id"], "perturbed": it["perturbed"], "judge_score": it["judge_score"]}
    key_path.write_text(json.dumps(key, indent=2))
    return len(items)


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--mock", action="store_true")
    e.add_argument("--n-perturbed", type=int, default=8)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--pace", type=float, default=0.0, help="seconds between Bedrock calls (RPM quota)")
    e.add_argument("--labels", type=Path, default=LABELS)
    e.add_argument("--key", type=Path, default=KEY)
    s = sub.add_parser("score")
    s.add_argument("--labels", type=Path, default=LABELS)
    s.add_argument("--key", type=Path, default=KEY)
    s.add_argument("--threshold", type=float, default=0.8)
    s.add_argument("--out", type=Path, default=REPORT)
    args = p.parse_args()

    if args.cmd == "export":
        n = export(args.mock, args.labels, args.key, args.n_perturbed, args.seed, args.pace)
        print(f"wrote {n} items to {args.labels} (blind); judge scores in {args.key}")
        return 0
    report = score(list(csv.DictReader(args.labels.open())), json.loads(args.key.read_text()), args.threshold)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
