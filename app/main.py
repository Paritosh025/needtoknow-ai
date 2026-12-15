import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.auth import DEMO_USERS, Principal, admin_principal, mint_token, principal
from app.config import readiness, settings
from app.db import audit, connection, fetch_all, record_audit
from app.graph import pipeline
from app.guardrails import StreamGuard, active_layers, classify_input
from app.jobs import BackgroundTaskQueue, JobQueue, create_job, get_job
from app.memory import history, list_messages, save_turn
from app.observability import initialize
from app.resilience import DependencyError, resilient

initialize()

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


_handler = logging.StreamHandler()
_handler.addFilter(RequestIdFilter())
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [req=%(request_id)s] %(message)s"))
logging.basicConfig(level=settings().log_level.upper(), handlers=[_handler], force=True)
log = logging.getLogger("needtoknow.api")

BASE = Path(__file__).resolve().parent


def _warm_up() -> None:
    """Open every remote connection once at start-up, so the first user question is not the slow one.

    Measured: the first question after a cold start took 8.8 s (1.3 s guard, 4.5 s retrieve) against about 3 s for
    the next ones; the difference was client creation, TLS handshakes and Pinecone's describe_index. Each step is
    best-effort: a missing key just skips it, and /ready still reports real dependency health.
    """
    started = time.perf_counter()
    cfg = settings()
    steps = []
    if cfg.aws_region:
        from app.aws import client, embed_query

        steps += [("bedrock", lambda: embed_query("warm-up")), ("s3", lambda: client("s3"))]
    if cfg.pinecone_api_key:
        from app.vector import ping

        steps.append(("pinecone", ping))
    if cfg.database_url:

        def wake_database():  # also wakes a suspended Neon compute before the first user needs it
            with connection() as conn:
                conn.execute("SELECT 1").fetchone()

        steps.append(("database", wake_database))
    steps.append(("graph", pipeline))

    def run(name_fn):
        name, fn = name_fn
        try:
            fn()
            return name, "ok"
        except Exception as exc:  # warm-up must never stop the server
            return name, type(exc).__name__

    with ThreadPoolExecutor(max_workers=max(1, len(steps))) as pool:
        results = dict(pool.map(run, steps))
    log.info("warm-up finished in %.0f ms: %s", (time.perf_counter() - started) * 1000, results)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings().warmup_on_start:
        threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    yield


app = FastAPI(title="NeedToKnow", docs_url="/api/docs", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

ACTION_WORDS = ("delete", "export", "send to", "update policy")


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    rid = request.headers.get("x-request-id", "")
    rid = rid if re.fullmatch(r"[A-Za-z0-9\-_.]{1,64}", rid) else uuid.uuid4().hex
    token = request_id_var.set(rid)
    request.state.request_id = rid
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = rid
    return response


def _error(request: Request, status: int, detail, headers: dict | None = None) -> JSONResponse:
    rid = getattr(request.state, "request_id", request_id_var.get())
    return JSONResponse(
        {"detail": detail, "request_id": rid}, status_code=status, headers={**(headers or {}), "X-Request-ID": rid}
    )


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    return _error(request, exc.status_code, exc.detail, getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return _error(request, 422, [{"loc": e.get("loc"), "msg": e.get("msg")} for e in exc.errors()])


@app.exception_handler(DependencyError)
async def dependency_error(request: Request, exc: DependencyError):
    log.error("dependency unavailable: %s (%s)", exc.dependency, exc)
    return _error(request, 503, f"{exc.dependency} is unavailable")


@app.exception_handler(LookupError)
async def not_found(request: Request, exc: LookupError):
    return _error(request, 404, "Not found")


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    status, detail = 500, "Internal server error"
    module = type(exc).__module__
    if module.startswith("psycopg"):
        status, detail = 503, "database is unavailable"
    elif module.startswith(("botocore", "boto3")):
        status, detail = 502, "upstream AWS service error"
    elif module.startswith("pinecone"):
        status, detail = 502, "vector store error"
    return _error(request, status, detail)


class Upload(BaseModel):
    filename: str = Field(min_length=1, max_length=180)
    allowed_groups: list[str] | None = Field(default=None, max_length=20)


class CompleteUpload(BaseModel):
    document_id: uuid.UUID


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: uuid.UUID | None = None


class FeedbackIn(BaseModel):
    document_id: str | None = Field(default=None, max_length=64)
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default="", max_length=500)


class ApprovalDecision(BaseModel):
    approve: bool


def job_queue(background: BackgroundTasks) -> JobQueue:
    return BackgroundTaskQueue(background)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "region": settings().aws_region, "demo_tokens": settings().enable_demo_tokens},
    )


@app.get("/health")
def health():
    return {"status": "ok", "configured": readiness(), "guardrail_layers": active_layers()}


@app.get("/ready")
def ready():
    from app.aws import client
    from app.vector import ping

    @resilient()
    def ping_db():
        with connection() as conn:
            conn.execute("SELECT 1").fetchone()

    @resilient()
    def ping_s3():
        if not settings().s3_bucket:
            raise DependencyError("s3", "S3_BUCKET is not configured")
        client("s3").head_bucket(Bucket=settings().s3_bucket)

    checks = {"database": ping_db, "pinecone": ping, "s3": ping_s3}
    with ThreadPoolExecutor(max_workers=len(checks)) as pool:
        futures = {name: pool.submit(fn) for name, fn in checks.items()}
    results = {}
    for name, fut in futures.items():
        exc = fut.exception()
        results[name] = "ok" if exc is None else "unavailable"
        if exc is not None:
            log.warning("readiness check failed: %s (%s)", name, type(exc).__name__)
    ok = all(v == "ok" for v in results.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "checks": results}, status_code=200 if ok else 503)


@app.get("/api/me")
def me(p: Principal = Depends(principal)):
    return {"subject": p.subject, "tenant": p.tenant, "groups": list(p.groups), "is_admin": p.admin}


@app.get("/api/dev/demo-tokens")
def demo_tokens():
    if not settings().enable_demo_tokens:
        raise HTTPException(404, "Not found")
    return {
        "users": [{**u, "token": mint_token(u["sub"], u["tenant"], u["groups"], u["is_admin"])} for u in DEMO_USERS]
    }


@app.post("/api/documents/uploads")
def create_upload(body: Upload, p: Principal = Depends(principal)):
    from app.aws import client

    suffix = Path(body.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(400, "Allowed types: PDF, DOCX, TXT, MD")
    groups = sorted(set(body.allowed_groups or p.groups))
    if not groups:
        raise HTTPException(400, "Document must be visible to at least one group")
    if not p.admin and not set(groups) <= set(p.groups):
        raise HTTPException(403, "You can only share documents with groups you belong to")
    if not settings().s3_bucket:
        raise DependencyError("s3", "S3_BUCKET is not configured")
    doc_id = str(uuid.uuid4())
    key = f"tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}"
    url = client("s3").generate_presigned_url(
        "put_object",
        Params={"Bucket": settings().s3_bucket, "Key": key, "ContentType": "application/octet-stream"},
        ExpiresIn=300,
    )
    with connection() as conn:
        conn.execute(
            """INSERT INTO documents(id, tenant_id, title, owner_sub, allowed_groups, s3_key, status, current_version)
               VALUES (%s,%s,%s,%s,%s,%s,'pending',1)""",
            (doc_id, p.tenant, body.filename, p.subject, groups, key),
        )
        audit(conn, p.subject, p.tenant, "upload_requested", {"document_id": doc_id, "allowed_groups": groups})
    return {
        "document_id": doc_id,
        "allowed_groups": groups,
        "upload_url": url,
        "headers": {"Content-Type": "application/octet-stream"},
    }


@app.post("/api/documents/complete", status_code=202)
def complete_upload(body: CompleteUpload, p: Principal = Depends(principal), queue: JobQueue = Depends(job_queue)):
    rows = fetch_all(
        "SELECT status, owner_sub FROM documents WHERE id=%s AND tenant_id=%s", (body.document_id, p.tenant)
    )
    if not rows or (rows[0]["owner_sub"] != p.subject and not p.admin):
        raise HTTPException(404, "Document not found")
    if rows[0]["status"] == "ready":
        return {"status": "ready", "job_id": None}
    job_id = create_job(p.tenant, str(body.document_id), p.subject)
    if job_id is None:
        raise HTTPException(409, "Ingestion already queued or running")
    queue.enqueue(job_id)
    return {"status": "queued", "job_id": job_id}


@app.get("/api/documents/jobs/{job_id}")
def job_status(job_id: uuid.UUID, p: Principal = Depends(principal)):
    job = get_job(p.tenant, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/api/documents")
def documents(p: Principal = Depends(principal)):
    rows = fetch_all(
        """SELECT id, title, status, current_version, created_at, allowed_groups FROM documents
           WHERE tenant_id=%s AND (allowed_groups && %s::text[] OR owner_sub=%s)
           ORDER BY created_at DESC LIMIT 100""",
        (p.tenant, list(p.groups), p.subject),
    )
    return {"documents": rows}


def _needs_approval(question: str) -> bool:
    return (
        settings().hitl_enabled
        and classify_input(question) is None
        and any(w in question.lower() for w in ACTION_WORDS)
    )


@resilient()
def _create_approval(p: Principal, question: str) -> str:
    with connection() as conn:
        row = conn.execute(
            "INSERT INTO approvals(tenant_id, requester, question, status) VALUES (%s,%s,%s,'pending') RETURNING id",
            (p.tenant, p.subject, question),
        ).fetchone()
        audit(conn, p.subject, p.tenant, "approval_requested", {"id": str(row["id"])})
    return str(row["id"])


def _audit_chat(p: Principal, conversation_id: uuid.UUID, result: dict, rid: str | None = None) -> None:
    status = result["status"]
    action = {"blocked": "guardrail_input_blocked", "guardrail_blocked": "guardrail_output_blocked"}.get(
        status, f"chat_{status}"
    )
    record_audit(
        p.subject,
        p.tenant,
        action,
        {
            "request_id": rid or request_id_var.get(),
            "conversation_id": str(conversation_id),
            "status": status,
            "guardrail": result.get("guardrail"),
            "rewrites": result.get("rewrites", 0),
            "cited_documents": [c["document_id"] for c in result.get("citations", [])],
            "retrieved_documents": sorted({s["document_id"] for s in result.get("sources", [])}),
            "latency_ms": result.get("latency_ms"),
            "first_token_ms": result.get("first_token_ms"),
            "trace": result.get("trace", []),
        },
    )


def _history_loader(p: Principal, conversation_id: uuid.UUID, is_new: bool):
    return None if is_new else (lambda: history(p.tenant, p.subject, conversation_id))


@app.post("/api/chat")
def ask(body: Ask, p: Principal = Depends(principal)):
    if _needs_approval(body.question):
        approval_id = _create_approval(p, body.question)
        return {
            "answer": "This request requires administrator approval before any action.",
            "sources": [],
            "citations": [],
            "status": "pending_approval",
            "approval_id": approval_id,
        }
    conversation_id = body.conversation_id or uuid.uuid4()
    result = pipeline().run(p, body.question, _history_loader(p, conversation_id, body.conversation_id is None))
    _audit_chat(p, conversation_id, result)
    if result["status"] == "blocked":
        raise HTTPException(400, f"Input guardrail blocked this request ({result['guardrail']['reason']}).")
    save_turn(p.tenant, p.subject, conversation_id, body.question, result["answer"])
    return {**result, "conversation_id": str(conversation_id), "request_id": request_id_var.get()}


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/api/chat/stream")
def ask_stream(body: Ask, p: Principal = Depends(principal)):
    from app.guardrails import BLOCKED_OUTPUT_MESSAGE, check_output, managed_enabled

    if _needs_approval(body.question):
        raise HTTPException(409, "This request requires approval; use /api/chat")
    conversation_id = body.conversation_id or uuid.uuid4()
    started = time.perf_counter()
    pipe = pipeline()
    result, state = pipe.prepare(p, body.question, _history_loader(p, conversation_id, body.conversation_id is None))
    if result["status"] == "blocked":
        _audit_chat(p, conversation_id, result)
        raise HTTPException(400, f"Input guardrail blocked this request ({result['guardrail']['reason']}).")
    rid = request_id_var.get()

    def events():
        meta = {
            "conversation_id": str(conversation_id),
            "request_id": rid,
            "sources": result["sources"],
            "trace": result["trace"],
        }
        yield _sse("meta", meta)
        final = dict(result)
        first_token_ms = None
        if result["status"] == "no_evidence":
            first_token_ms = round((time.perf_counter() - started) * 1000, 2)
            yield _sse("token", {"text": result["answer"]})
        else:
            guard = StreamGuard()
            try:
                for delta in pipe.stream_answer(state):
                    safe = guard.feed(delta)
                    if guard.blocked:
                        break
                    if safe:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - started) * 1000, 2)
                        yield _sse("token", {"text": safe})
                if not guard.blocked:
                    tail = guard.flush()
                    if tail:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - started) * 1000, 2)
                        yield _sse("token", {"text": tail})
            except Exception:
                log.exception("stream generation failed")
                yield _sse("error", {"detail": "generation failed", "request_id": rid})
                return
            answer = guard.text
            status = "answered"
            if guard.blocked:
                answer, status = BLOCKED_OUTPUT_MESSAGE, "guardrail_blocked"
            elif managed_enabled():
                verdict = check_output(answer)
                if verdict.blocked:
                    answer, status = verdict.text, "guardrail_blocked"
            from app.graph import extract_citations

            final.update(
                answer=answer,
                status=status,
                citations=[] if status != "answered" else extract_citations(answer, result["sources"]),
                guardrail={"stage": "output", "findings": sorted(guard.findings)} if guard.findings else None,
            )
            if status != "answered":
                final["sources"] = []
        # Streamed turns used to be audited with latency_ms=None; record total time and time to first token.
        final["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        final["first_token_ms"] = first_token_ms
        try:
            _audit_chat(p, conversation_id, final, rid)
            save_turn(p.tenant, p.subject, conversation_id, body.question, final["answer"])
        except Exception:
            log.exception("failed to persist streamed turn")
        yield _sse("done", {k: final.get(k) for k in ("answer", "status", "citations", "guardrail", "rewrites")})

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.get("/api/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: uuid.UUID, p: Principal = Depends(principal)):
    return {"conversation_id": str(conversation_id), "messages": list_messages(p.tenant, p.subject, conversation_id)}


@app.post("/api/feedback")
def feedback(body: FeedbackIn, p: Principal = Depends(principal)):
    @resilient()
    def save():
        with connection() as conn:
            conn.execute(
                "INSERT INTO feedback(tenant_id, actor, rating, note, document_id) VALUES (%s,%s,%s,%s,%s)",
                (p.tenant, p.subject, body.rating, body.note, body.document_id),
            )

    save()
    return {"saved": True}


@app.get("/api/admin/metrics")
def metrics(p: Principal = Depends(admin_principal)):
    return {
        "documents": fetch_all(
            "SELECT status, count(*) AS total FROM documents WHERE tenant_id=%s GROUP BY status", (p.tenant,)
        ),
        "ingestion_jobs": fetch_all(
            "SELECT status, count(*) AS total FROM ingestion_jobs WHERE tenant_id=%s GROUP BY status", (p.tenant,)
        ),
        "chat_outcomes": fetch_all(
            """SELECT action, count(*) AS total FROM audit_events
               WHERE tenant_id=%s AND (action LIKE 'chat_%%' OR action LIKE 'guardrail_%%') GROUP BY action""",
            (p.tenant,),
        ),
        "feedback": fetch_all(
            "SELECT rating, count(*) AS total FROM feedback WHERE tenant_id=%s GROUP BY rating", (p.tenant,)
        ),
    }


@app.get("/api/approvals")
def list_approvals(p: Principal = Depends(admin_principal)):
    rows = fetch_all(
        """SELECT id, requester, question, status, reviewer, created_at, reviewed_at FROM approvals
           WHERE tenant_id=%s ORDER BY created_at DESC LIMIT 100""",
        (p.tenant,),
    )
    return {"approvals": rows}


@app.post("/api/approvals/{approval_id}/decision")
def decide(approval_id: uuid.UUID, body: ApprovalDecision, p: Principal = Depends(admin_principal)):
    status = "approved" if body.approve else "rejected"
    with connection() as conn:
        row = conn.execute(
            """UPDATE approvals SET status=%s, reviewer=%s, reviewed_at=now()
               WHERE id=%s AND tenant_id=%s AND status='pending' RETURNING id""",
            (status, p.subject, approval_id, p.tenant),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Pending approval not found")
        audit(conn, p.subject, p.tenant, "approval_decided", {"id": str(approval_id), "approved": body.approve})
    # An approval is a decision record only; nothing destructive is executed automatically.
    return {"status": status, "executed": False}


@app.get("/api/admin/guardrails")
def guardrail_metrics(p: Principal = Depends(admin_principal)):
    from app.guardrails import INJECTION, PII, SECRETS

    rows = fetch_all(
        """SELECT action, count(*) AS total FROM audit_events
           WHERE tenant_id=%s AND action IN ('guardrail_input_blocked','guardrail_output_blocked')
           GROUP BY action ORDER BY action""",
        (p.tenant,),
    )
    return {
        "events": rows,
        "layers": active_layers(),
        "regex": {"injection_patterns": len(INJECTION), "secret_patterns": len(SECRETS), "pii_patterns": len(PII)},
        "managed_bedrock_guardrails": "bedrock_guardrails" in active_layers(),
    }
