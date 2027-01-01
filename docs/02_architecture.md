# NeedToKnow: architecture

![NeedToKnow architecture](architecture.png)

## 1. Problem

Companies want one assistant over all their internal documents (HR, legal, engineering, finance). A plain RAG system
retrieves the most similar passages regardless of who is asking, so an engineer can receive a passage from a
confidential HR file. Under the GDPR (DSGVO) that is a personal-data breach, and the EU AI Act asks for logging and
human oversight of AI systems used in the workplace.

NeedToKnow answers questions **only from documents the asker is allowed to read**, refuses when it lacks evidence,
and records who asked what and which documents were used.

Design goals:
- Authorization is enforced at retrieval time, inside the vector query, never by filtering the LLM's output.
- Every answer is grounded in cited passages, or the system says it does not know.
- Multi-tenant: several companies share one deployment without seeing each other's data.
- Observable and auditable without sending document content to third parties.

## 2. Components

| Component | Technology | Role |
| --- | --- | --- |
| API and UI | FastAPI, static HTML/JS | Auth, chat (JSON and streaming), uploads, admin views |
| Agent workflow | LangGraph `StateGraph` | Guard → retrieve → grade → rewrite/refuse → generate → guard |
| Embeddings | Bedrock Titan Text Embeddings V2 (1024-d) | Query and chunk vectors |
| Chat and judge | Bedrock Nova Lite (`converse`, `converse_stream`) | Answers, evidence judging, query rewriting |
| Vector store | Pinecone serverless | One namespace per tenant, ACL metadata per chunk |
| Document store | S3 (presigned PUT) | Original files; browsers upload directly |
| Database | PostgreSQL (Neon) | Documents, jobs, audit log, approvals, chat history, feedback |
| Guardrails | Regex layer + optional Bedrock Guardrails | Prompt-injection and data-leak screening |
| Observability | LangSmith + `audit_events` table | Traces (content hidden by default) and a business audit trail |
| Delivery | GitHub Actions, ECR, EC2 | Test → image → deploy with health checks |

## 3. Agent workflow

The graph in `app/graph.py` branches; it is not a fixed pipeline.

```
START → input_guard ──blocked──→ END
              │
              ▼
          retrieve ──→ grade_evidence ──kept ≥ 1──→ generate → output_guard → END
              ▲               │
              │        none kept, rewrites < 2
              └── rewrite_query ◄┘
                              │
                       none kept, rewrites = 2
                              ▼
                         no_evidence → END
```

- **input_guard** screens the question (regex patterns, then Bedrock Guardrails if configured). Blocked questions
  stop here and are audited.
- **retrieve** embeds the question and queries the caller's tenant namespace with the ACL filter (section 4).
  Conversation memory is fetched in parallel with retrieval.
- **grade_evidence** scores each passage: similarity ≥ `GRADE_HIGH` (0.55) is kept without an LLM call, below
  `GRADE_LOW` (0.25) is dropped, and the uncertain band goes to **one batched LLM judge call**. In the mock eval this
  pre-filter cut judge calls from 220 to 30.
- **rewrite_query** reformulates the question and loops back to retrieval, at most `MAX_REWRITES` = 2 times.
- **no_evidence** returns an explicit "I could not find this in documents you can access" instead of guessing.
- **generate** answers only from kept passages, citing them as `[S1]…[Sn]`, which are mapped back to document ids.
- **output_guard** checks the answer for leaked secrets or personal data. In streaming mode, `generate` is replaced
  by `prepare_stream` and the guard runs sentence by sentence while tokens stream to the browser.

Every node appends a trace entry (name, duration, decision), returned with the answer and shown in the UI.

**Human-in-the-loop.** If a question asks the assistant to perform an action (for example "delete", "approve",
"send"), the API creates a pending row in `approvals`. An admin approves or rejects it under
`/api/approvals/{id}/decision`. A decision is recorded and audited; it never triggers an action automatically.

## 4. Security and tenant isolation

| Layer | Enforcement |
| --- | --- |
| Identity | JWT (HS256, secret ≥ 32 characters) with `sub`, `tenant`, `groups`, `is_admin`; issuer and audience checked. `TokenVerifier` is a protocol, so an OIDC provider (Entra ID, Okta, Cognito) can replace it. |
| Vector search | Namespace `tenant-<id>` **and** metadata filter `tenant_id = caller AND (allowed_groups ∈ caller.groups OR owner_sub = caller)` |
| SQL | Every query is scoped by `tenant_id`; chat history also by `subject` |
| Uploads | Presigned URLs per tenant prefix; the owner and allowed groups are set at upload time |
| Admin routes | Require `is_admin` (metrics, approvals, guardrail stats) |
| Demo tokens | The demo-token endpoint is off unless `ENABLE_DEMO_TOKENS=true` |

Isolation is measured, not assumed: the ACL test runs 4 identities across 2 tenants and checks every retrieved
passage. Result: **0 leaks in 660 retrieved passages**.

## 5. Guardrails

Two layers:
1. **Regex layer** (`app/guardrails.py`): prompt-injection phrases, system-prompt extraction, secrets (AWS keys,
   private keys, tokens) and personal data patterns. Cost: p50 63.5 µs per check.
2. **Bedrock Guardrails** (`apply_guardrail`), if `BEDROCK_GUARDRAIL_ID` is set: managed content and PII filters.

Red-team set of 68 cases. Regex layer alone: input attacks blocked 24/26 (92.3%; 88.5% before input normalisation),
output leaks caught 15/15 (100%), 0 false positives. With Bedrock Guardrails (prompt-attack filter HIGH, content
filters LOW, AWS key and card detectors): **26/26 (100%)** of input attacks blocked, **0 false positives** on 27
benign cases and on all 33 RAG-eval questions. On 20 new cases written after these changes: regex 8/10 attacks,
both layers 9/10, 0/10 false positives. Two false positives found on the way (Bedrock's PASSWORD detector, the MISCONDUCT filter at MEDIUM) shaped
that configuration; see EXPERIMENTS.md §4b.

## 6. Ingestion

1. The browser asks `POST /api/documents/uploads` for a presigned S3 URL and uploads the file directly.
2. `POST /api/documents/complete` returns **202** and enqueues an `ingestion_jobs` row. The `JobQueue` protocol runs
   jobs as FastAPI background tasks locally and is shaped for SQS in production.
3. `worker/ingest.py` parses the file, chunks it, embeds chunks in parallel (`INGEST_WORKERS` = 4) and upserts to
   Pinecone in batches with the ACL metadata. The job moves through queued → running → succeeded or failed, with an
   attempt counter.

All AWS and Pinecone calls retry only transient errors, with exponential backoff and jitter (tenacity). Query
embeddings are cached in an LRU cache with a TTL.

## 7. Data model

Six tables, all keyed by `tenant_id` (`infra/schema.sql`):

| Table | Purpose |
| --- | --- |
| `documents` | Title, owner, `allowed_groups` (GIN-indexed), S3 key, status, version |
| `ingestion_jobs` | Job status, attempts, last error |
| `chat_messages` | Conversation history per user |
| `feedback` | Thumbs up/down per answer, optional note |
| `audit_events` | Actor, action, JSON detail (questions, document ids used, blocks, decisions) |
| `approvals` | Human-in-the-loop requests and decisions |

## 8. Observability

- **LangSmith** traces the graph and each Bedrock embedding, chat, judge and rewrite call, the Pinecone search and
  ingestion jobs. Prompts, passages and answers are hidden by default (`LANGSMITH_CAPTURE_CONTENT=false`), so only
  span names, timings, nesting and errors leave the server. The EU endpoint is supported.
- **Audit log** in Postgres answers "who saw what, when" for compliance reviews.
- `/api/admin/metrics` reports request counts, latency and feedback; `/health` and `/ready` serve load balancers.

## 9. CI/CD and deployment

`.github/workflows/cicd.yaml` ("NeedToKnow CI/CD"):
1. **Integration:** ruff, pytest (169 tests), security scans (Bandit on our code, pip-audit on dependencies), guardrail eval and mock RAG eval, all offline.
2. **Delivery:** multi-stage Docker build (`python:3.12.11-slim-bookworm`, non-root user) pushed to Amazon ECR.
3. **Deployment:** a self-hosted runner on EC2 (`needtoknow-ec2`) logs in to ECR with the instance role, pulls the
   image, validates the host configuration, replaces the container and checks `/health` and `/ready` before
   finishing. Runtime settings live in `/opt/needtoknow/.env` on the instance (mode 600).

**Credentials, least privilege:** GitHub holds only a CI user that can push to this one ECR repository. The EC2 host
has no AWS keys: its instance role (IMDSv2) grants ECR pull, Bedrock and access to the one S3 bucket. The host is a
t3.small shared with TripPolicy Copilot, reachable only from the owner's IP and started on demand.

## 10. Measured results

Offline results (mock LLM and vector store, or simulated latencies). Details in [EXPERIMENTS.md](../EXPERIMENTS.md).

| Measure | Result |
| --- | --- |
| Tenant/ACL leaks | 0 of 660 retrieved passages |
| RAG mock eval (33 cases) | hit@5 1.0; expected fact in answer 0.862; correct refusals 4/4 |
| Judge-call pre-filter | 220 → 30 LLM judge calls |
| Parallel embedding (64 chunks, simulated 40 ms/call) | 2783 ms → 352 ms with 8 workers (7.9×); live, 8 workers hit the Bedrock quota, so the default is 4 |
| Embedding cache | 99 → 32 embedding calls |
| Memory fetch overlapped with retrieval | 113.8 → 73.4 ms |
| Regex guardrails | 92.3% input blocks, 100% output leaks caught, 0 false positives |

Live results (Bedrock eu-north-1, Pinecone, Neon; 33 hand-written cases):

| Measure | Result |
| --- | --- |
| Hit-rate@5 / answer accuracy / refusals | 1.0 / 1.0 (29/29) / 4 of 4 |
| Faithfulness (LLM-judged) / forbidden-document exposures | 1.0 / 0 |
| Chat latency p50 / p95 | 2.37 s / 3.63 s |
| Injection block rate with Bedrock Guardrails | 100% (26/26) on the red-team set, 9/10 on new cases, 0 false positives |
| Judge share after the score pre-filter | 10% of graded passages |
| Ingestion embedding, 1 → 4 workers | 5.7 s → 2.2 s |

Still pending: a load test, which needs a higher Bedrock quota and a separate load-generating host.
