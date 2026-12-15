"""Agentic RAG graph.

input_guard -> retrieve -> grade_evidence -> generate -> output_guard
                  ^              |
                  |              +--> rewrite_query (bounded by MAX_REWRITES)
                  +--------------+
                                 +--> no_evidence
"""

import operator
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import wraps
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.guardrails import InputVerdict, OutputVerdict
from app.resilience import retry_counter

NO_EVIDENCE_MESSAGE = "I could not find supporting evidence in documents you are authorized to access."
BLOCKED_INPUT_MESSAGE = "Input guardrail blocked this request."

_io_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="ntk-io")


@dataclass
class Services:
    embed: Callable[[str], list[float]]
    search: Callable[[Any, list[float], int], list[dict]]
    judge: Callable[[str, list[dict]], set[int]]
    rewrite: Callable[[str, list[dict], list[str]], str]
    generate: Callable[[str, list[dict], list[dict]], str]
    generate_stream: Callable[[str, list[dict], list[dict]], Iterator[str]]
    input_guard: Callable[[str], InputVerdict]
    output_guard: Callable[[str], OutputVerdict]


def default_services() -> Services:
    from app import aws, guardrails, vector

    return Services(
        embed=aws.embed_query,
        search=vector.search,
        judge=aws.judge,
        rewrite=aws.rewrite,
        generate=aws.generate,
        generate_stream=aws.generate_stream,
        input_guard=guardrails.check_input,
        output_guard=guardrails.check_output,
    )


class State(TypedDict, total=False):
    principal: Any
    question: str
    query: str
    queries: list[str]
    rewrites: int
    history_future: Future | None
    passages: list[dict]
    kept: list[dict]
    answer: str
    status: str
    sources: list[dict]
    citations: list[dict]
    guardrail: dict
    trace: Annotated[list[dict], operator.add]


def history_of(s: State) -> list[dict]:
    future = s.get("history_future")
    return future.result() if future is not None else []


def traced(name: str):
    """Times a node, counts retries inside it, and appends one trace entry to the state."""

    def decorate(fn):
        @wraps(fn)
        def run(s: State) -> dict:
            counter = [0]
            token = retry_counter.set(counter)
            start = time.perf_counter()
            try:
                update = fn(s) or {}
            finally:
                retry_counter.reset(token)
            info = update.pop("_trace", {})
            entry = {"node": name, "ms": round((time.perf_counter() - start) * 1000, 2), "retries": counter[0], **info}
            return {**update, "trace": [entry]}

        return run

    return decorate


def source_of(i: int, p: dict) -> dict:
    m = p.get("metadata", {})
    return {
        "label": f"S{i + 1}",
        "document_id": m.get("document_id", ""),
        "title": m.get("title", ""),
        "page": m.get("page", 1),
        "score": round(float(p.get("score", 0.0)), 4),
        "excerpt": m.get("text", "")[:320],
    }


def extract_citations(answer: str, sources: list[dict]) -> list[dict]:
    by_label = {s["label"]: s for s in sources}
    seen, cited = set(), []
    for label in re.findall(r"\[(S\d+)\]", answer or ""):
        src = by_label.get(label)
        if src and src["document_id"] not in seen:
            seen.add(src["document_id"])
            cited.append(
                {"document_id": src["document_id"], "title": src["title"], "label": label, "model_cited": True}
            )
    if cited:
        return cited
    # The model omitted markers: fall back to every passage it was given so the answer is still attributable.
    for src in sources:
        if src["document_id"] not in seen:
            seen.add(src["document_id"])
            cited.append(
                {"document_id": src["document_id"], "title": src["title"], "label": src["label"], "model_cited": False}
            )
    return cited


def build_graph(services: Services, stream: bool = False):
    cfg = settings()

    @traced("input_guard")
    def input_guard(s: State) -> dict:
        verdict = services.input_guard(s["question"])
        if verdict.blocked:
            return {
                "status": "blocked",
                "answer": BLOCKED_INPUT_MESSAGE,
                "guardrail": {"stage": "input", "reason": verdict.reason, "layer": verdict.layer},
                "_trace": {"blocked": True, "reason": verdict.reason, "layer": verdict.layer},
            }
        return {"query": s["question"], "queries": [s["question"]], "rewrites": 0, "_trace": {"blocked": False}}

    @traced("retrieve")
    def retrieve(s: State) -> dict:
        hits = services.search(s["principal"], services.embed(s["query"]), cfg.top_k)
        return {
            "passages": hits,
            "_trace": {
                "attempt": s.get("rewrites", 0),
                "hits": len(hits),
                "top_score": round(max((h["score"] for h in hits), default=0.0), 4),
                "documents": sorted({h["metadata"].get("document_id", "") for h in hits}),
            },
        }

    @traced("grade_evidence")
    def grade_evidence(s: State) -> dict:
        passages = s.get("passages", [])
        accepted = [p for p in passages if p["score"] >= cfg.grade_high]
        borderline = [p for p in passages if cfg.grade_low <= p["score"] < cfg.grade_high]
        judged_keep: list[dict] = []
        if borderline:
            relevant = services.judge(s["question"], borderline)
            judged_keep = [p for i, p in enumerate(borderline) if i in relevant]
        kept = sorted(accepted + judged_keep, key=lambda p: p["score"], reverse=True)
        return {
            "kept": kept,
            "_trace": {
                "kept": len(kept),
                "dropped": len(passages) - len(kept),
                "auto_accepted": len(accepted),
                "below_threshold": len(passages) - len(accepted) - len(borderline),
                "llm_judged": len(borderline),
                "llm_kept": len(judged_keep),
            },
        }

    def route_after_grade(s: State) -> str:
        if s.get("kept"):
            return "generate"
        if s.get("rewrites", 0) < cfg.max_rewrites:
            return "rewrite_query"
        return "no_evidence"

    @traced("rewrite_query")
    def rewrite_query(s: State) -> dict:
        new_query = services.rewrite(s["question"], history_of(s), s.get("queries", []))
        return {
            "query": new_query,
            "queries": s.get("queries", []) + [new_query],
            "rewrites": s.get("rewrites", 0) + 1,
            "_trace": {"rewrite": s.get("rewrites", 0) + 1},
        }

    @traced("no_evidence")
    def no_evidence(s: State) -> dict:
        return {
            "answer": NO_EVIDENCE_MESSAGE,
            "status": "no_evidence",
            "sources": [],
            "citations": [],
            "_trace": {"rewrites_used": s.get("rewrites", 0)},
        }

    @traced("generate")
    def generate(s: State) -> dict:
        sources = [source_of(i, p) for i, p in enumerate(s["kept"])]
        answer = services.generate(s["question"], s["kept"], history_of(s))
        return {
            "answer": answer,
            "status": "answered",
            "sources": sources,
            "citations": extract_citations(answer, sources),
            "_trace": {"passages": len(sources)},
        }

    @traced("prepare_stream")
    def prepare_stream(s: State) -> dict:
        sources = [source_of(i, p) for i, p in enumerate(s["kept"])]
        return {"status": "streaming", "sources": sources, "_trace": {"passages": len(sources)}}

    @traced("output_guard")
    def output_guard(s: State) -> dict:
        verdict = services.output_guard(s["answer"])
        if verdict.blocked:
            return {
                "answer": verdict.text,
                "status": "guardrail_blocked",
                "sources": [],
                "citations": [],
                "guardrail": {"stage": "output", "findings": verdict.findings, "layer": verdict.layer},
                "_trace": {"blocked": True, "findings": verdict.findings},
            }
        update = {"answer": verdict.text, "_trace": {"blocked": False, "redacted": verdict.findings}}
        if verdict.findings:
            update["guardrail"] = {"stage": "output", "redacted": verdict.findings, "layer": verdict.layer}
        return update

    g = StateGraph(State)
    g.add_node("input_guard", input_guard)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_evidence", grade_evidence)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("no_evidence", no_evidence)
    g.add_edge(START, "input_guard")
    g.add_conditional_edges(
        "input_guard", lambda s: END if s.get("status") == "blocked" else "retrieve", {END: END, "retrieve": "retrieve"}
    )
    g.add_edge("retrieve", "grade_evidence")
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("no_evidence", END)
    if stream:
        g.add_node("generate", prepare_stream)
        g.add_edge("generate", END)
    else:
        g.add_node("generate", generate)
        g.add_node("output_guard", output_guard)
        g.add_edge("generate", "output_guard")
        g.add_edge("output_guard", END)
    g.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query", "no_evidence": "no_evidence"},
    )
    return g.compile()


class Pipeline:
    def __init__(self, services: Services | None = None):
        self.services = services or default_services()
        self.graph = build_graph(self.services)
        self.stream_graph = build_graph(self.services, stream=True)

    def _initial(self, principal, question: str, load_history: Callable[[], list] | None) -> State:
        # The Postgres memory fetch overlaps with guard + embedding + Pinecone; nodes block on it only when needed.
        future = _io_pool.submit(load_history) if load_history else None
        return {"principal": principal, "question": question, "history_future": future, "trace": []}

    @staticmethod
    def _result(r: State) -> dict:
        return {
            "answer": r.get("answer", ""),
            "status": r.get("status", "answered"),
            "sources": r.get("sources", []),
            "citations": r.get("citations", []),
            "guardrail": r.get("guardrail"),
            "queries": r.get("queries", []),
            "rewrites": r.get("rewrites", 0),
            "trace": r.get("trace", []),
        }

    def run(self, principal, question: str, load_history: Callable[[], list] | None = None) -> dict:
        start = time.perf_counter()
        result = self._result(self.graph.invoke(self._initial(principal, question, load_history)))
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result

    def prepare(self, principal, question: str, load_history: Callable[[], list] | None = None) -> tuple[dict, State]:
        """Runs everything up to generation; the caller streams the answer and applies the output guard."""
        state = self.stream_graph.invoke(self._initial(principal, question, load_history))
        result = self._result(state)
        result["kept"] = state.get("kept", [])
        return result, state

    def stream_answer(self, state: State) -> Iterator[str]:
        return self.services.generate_stream(state["question"], state.get("kept", []), history_of(state))


_pipeline: Pipeline | None = None


def pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline
