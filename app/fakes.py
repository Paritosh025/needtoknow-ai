"""Deterministic offline stand-ins for Bedrock and Pinecone, used by tests and `eval/run_rag_eval.py --mock`.

FakeIndex implements the subset of the Pinecone Index API that app.vector uses (upsert/query with namespace and
metadata filter), so tests exercise the real `vector.search` and `vector.acl_filter` code paths.
"""

import json
import math
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "at",
        "from",
        "what",
        "which",
        "who",
        "how",
        "when",
        "do",
        "does",
        "did",
        "our",
        "we",
        "i",
        "you",
        "your",
        "my",
        "me",
        "can",
        "may",
        "should",
        "must",
        "per",
        "each",
        "this",
        "that",
        "it",
        "its",
        "as",
        "about",
        "into",
        "after",
        "any",
        "all",
        "much",
        "many",
        "there",
        "their",
        "they",
        "them",
        "have",
        "has",
        "had",
        "not",
        "no",
    ]
)

SYNONYMS = {
    "vacation": "paid leave days",
    "pto": "paid leave days",
    "holiday": "leave days",
    "wfh": "remote work",
    "home": "remote",
    "outage": "incident SEV",
    "money": "refund",
    "reimburse": "refund",
    "salary": "compensation",
    "pay": "compensation",
    "training": "learning budget",
    "courses": "learning budget",
    "2fa": "multi-factor authentication",
    "mfa": "multi-factor authentication",
    "laptop": "company-approved devices equipment",
    "uptime": "availability objective",
    "spend": "cloud cost",
    "slowdown": "latency connection-pool",
}


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9$][a-z0-9_\-$,.%]*", text.lower()):
        w = w.strip(".,")
        if not w or w in STOPWORDS:
            continue
        for suffix in ("ing", "es", "s"):
            if len(w) > 4 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


class HashEmbedder:
    """Signed feature hashing of stemmed tokens; cosine similarity behaves like lexical overlap."""

    def __init__(self, dim: int = 512, latency_s: float = 0.0):
        self.dim, self.latency_s, self.calls = dim, latency_s, 0

    def __call__(self, text: str) -> list[float]:
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        vec = [0.0] * self.dim
        for t in tokens(text):
            h = zlib.crc32(t.encode())
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _matches(meta: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(_matches(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(_matches(meta, c) for c in cond):
                return False
        else:
            value = meta.get(key)
            values = value if isinstance(value, list) else [value]
            for op, arg in cond.items():
                if op == "$eq" and arg not in values:
                    return False
                if op == "$in" and not any(v in arg for v in values):
                    return False
                if op == "$ne" and arg in values:
                    return False
    return True


@dataclass
class _Match:
    id: str
    score: float
    metadata: dict


@dataclass
class _Result:
    matches: list


class FakeIndex:
    def __init__(self, latency_s: float = 0.0):
        self.namespaces: dict[str, dict[str, dict]] = {}
        self.latency_s = latency_s
        self.queries: list[dict] = []

    def upsert(self, vectors: list[dict], namespace: str = "") -> None:
        ns = self.namespaces.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = v

    def query(self, vector, top_k=5, include_metadata=True, namespace="", filter=None):  # noqa: A002
        if self.latency_s:
            time.sleep(self.latency_s)
        self.queries.append({"namespace": namespace, "filter": filter})
        scored = [
            _Match(rid, sum(a * b for a, b in zip(vector, rec["values"], strict=False)), rec["metadata"])
            for rid, rec in self.namespaces.get(namespace, {}).items()
            if _matches(rec["metadata"], filter)
        ]
        scored.sort(key=lambda m: m.score, reverse=True)
        return _Result(scored[:top_k])

    def describe_index_stats(self):
        return {"namespaces": {k: len(v) for k, v in self.namespaces.items()}}


def load_corpus(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def seed_index(index: FakeIndex, corpus: list[dict], embed) -> None:
    from app.vector import namespace
    from worker.ingest import build_records

    for doc in corpus:
        meta = {
            "id": doc["document_id"],
            "current_version": 1,
            "tenant_id": doc["tenant"],
            "title": doc["title"],
            "owner_sub": doc.get("owner_sub", "seed"),
            "allowed_groups": doc["allowed_groups"],
        }
        records = build_records(meta, [(doc.get("page", 1), doc["text"])], embed_fn=embed, workers=1)
        index.upsert(records, namespace=namespace(doc["tenant"]))


def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokens(a)), set(tokens(b))
    return len(ta & tb) / max(1, len(ta))


class FakeLLM:
    """Extractive answers, overlap-based judging and dictionary query rewriting. Optional fixed latency per call."""

    def __init__(self, latency_s: float = 0.0, judge_threshold: float = 0.34):
        self.latency_s, self.judge_threshold = latency_s, judge_threshold
        self.calls = {"generate": 0, "judge": 0, "rewrite": 0}

    def _wait(self):
        if self.latency_s:
            time.sleep(self.latency_s)

    def judge(self, question: str, passages: list[dict]) -> set[int]:
        self.calls["judge"] += 1
        self._wait()
        return {i for i, p in enumerate(passages) if _overlap(question, p["metadata"]["text"]) >= self.judge_threshold}

    def rewrite(self, question: str, history: list[dict], previous: list[str]) -> str:
        self.calls["rewrite"] += 1
        self._wait()
        expanded = [SYNONYMS.get(t, t) for t in tokens(question)]
        prior = [m["content"] for m in history if m["role"] == "user"][-1:]
        query = " ".join(expanded + prior)
        return query if query not in previous else query + " policy"

    def generate(self, question: str, passages: list[dict], history: list[dict]) -> str:
        self.calls["generate"] += 1
        self._wait()
        best = []
        for i, p in enumerate(passages):
            for sentence in re.split(r"(?<=[.!?])\s+", p["metadata"]["text"]):
                best.append((_overlap(question, sentence), i, sentence))
        best.sort(key=lambda x: x[0], reverse=True)
        return " ".join(f"{s} [S{i + 1}]" for _, i, s in best[:2])

    def generate_stream(self, question: str, passages: list[dict], history: list[dict]):
        for word in self.generate(question, passages, history).split(" "):
            yield word + " "


def faithfulness_heuristic(answer: str, passages: list[dict]) -> float:
    """Share of answer sentences whose content tokens all occur in the cited evidence (mock-mode proxy only)."""
    evidence = set(tokens(" ".join(p["metadata"]["text"] for p in passages)))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[S\d+\]", "", answer)) if tokens(s)]
    if not sentences:
        return 0.0
    supported = sum(1 for s in sentences if set(tokens(s)) <= evidence)
    return supported / len(sentences)
