# NeedToKnow: Secure Enterprise RAG Assistant

**A permission-aware enterprise knowledge assistant on AWS Bedrock, Pinecone and LangGraph.**

> Deployed on **AWS EC2** by GitHub Actions on every push to `main`. The server is private (IP-restricted),
> so there is no public demo link; a live walkthrough is available on request.

Employees ask questions about internal documents (HR, legal, engineering, finance). Every answer is generated
only from documents that employee is entitled to see (tenant + group ACLs). Input and output pass through guardrails,
and every request leaves an audit record.

## The problem

Naive enterprise RAG puts every document into one vector index and lets the LLM answer from whatever is most similar.
That leaks confidential content across roles and customers: an engineer asks about "salary bands" and gets the HR
compensation file, or one tenant's contract shows up in another tenant's answer. For German and EU companies this is
a GDPR (DSGVO) data-minimisation and access-control problem. Under the EU AI Act it is also a transparency and
logging requirement. NeedToKnow enforces authorization **before** retrieval, not in the prompt.

## Architecture

![NeedToKnow architecture](docs/architecture.png)

Full documentation: [setup guide](docs/01_setup_guide.md) · [architecture](docs/02_architecture.md) ·
[project documentation (PDF)](docs/NeedToKnow_Project_Documentation.pdf).

```mermaid
flowchart LR
    UI[Browser UI] -- "Bearer JWT" --> API[FastAPI]
    API -- verify HS256 / OIDC-ready --> AUTH[Principal: sub, tenant, groups, is_admin]
    API --> G[LangGraph agent]
    G -- "embed (TTL-cached)" --> BR[Bedrock Titan v2]
    G -- "query: namespace=tenant + ACL filter" --> PC[(Pinecone)]
    G -- "judge / rewrite / answer (converse, converse_stream)" --> LLM[Bedrock Nova]
    G -. optional .-> BG[Bedrock Guardrails]
    API -- "memory, audit, jobs, approvals" --> PG[(PostgreSQL)]
    UI -- presigned PUT --> S3[(S3)]
    API -- enqueue --> Q[Job queue: BackgroundTasks / SQS-ready]
    Q --> W[Ingestion worker: parse, chunk, parallel embed, batched upsert]
    W --> S3 & BR & PC & PG
```

### The agentic graph (`app/graph.py`)

```mermaid
flowchart TD
    S([START]) --> IG[input_guard]
    IG -- blocked --> E([END])
    IG --> R[retrieve<br/>ACL-filtered]
    R --> GE[grade_evidence<br/>score pre-filter + LLM judge for borderline]
    GE -- kept passages --> GEN[generate<br/>cites S1..Sn mapped to document ids]
    GE -- "none, rewrites < MAX_REWRITES" --> RW[rewrite_query]
    RW --> R
    GE -- "none, budget exhausted" --> NE[no_evidence]
    GEN --> OG[output_guard<br/>block secrets, redact PII]
    OG --> E
    NE --> E
```

- **Grading is cheap first, LLM second.** Passages scoring below `GRADE_LOW` are dropped and passages above
  `GRADE_HIGH` are accepted without an LLM call. Only the borderline band goes to one batched Bedrock
  LLM-as-judge call, which returns structured JSON (`{"relevant": [1, 3]}`).
- **Bounded self-correction.** If nothing survives grading, the agent rewrites the query using the conversation
  history and the queries it has already tried, then retrieves again, at most `MAX_REWRITES` times.
  After that it refuses (`no_evidence`) instead of guessing.
- **Per-node trace.** Every node records latency, retries used, hits, kept/dropped counts and retrieved document ids.
  The trace is returned in the API response and written to `audit_events`.
- **Citations.** The model cites `[S1]`, `[S2]` and the API maps those to `document_id`s. If the model omits
  markers, all passages it was given are attached and flagged `model_cited: false`.

## Security model

| Layer | Control |
| --- | --- |
| Identity | `Authorization: Bearer <JWT>` verified with PyJWT (HS256, required `exp/iss/aud/sub`, `alg=none` rejected). Claims: `sub`, `tenant`, `groups`, `is_admin`. `TokenVerifier` is a protocol, so an OIDC/JWKS (RS256) verifier can replace it without touching endpoints. |
| Vector store | Each tenant has its own Pinecone **namespace** (`tenant-<id>`), and each query also carries a metadata filter: `tenant_id == tenant AND (allowed_groups ∈ user.groups OR owner_sub == user)`. The two checks are independent, so a mis-namespaced record still won't leak. |
| Relational store | Every SQL query is scoped `WHERE tenant_id = %s`. Document listing also applies `allowed_groups && user.groups`, and conversations are additionally scoped to `subject`. |
| Uploads | Users can only share a document with groups they belong to (admins excepted). S3 keys are tenant-prefixed and uploads go through 5-minute presigned PUTs. |
| Guardrails | Fast regex layer: 16 prompt-injection / jailbreak / cross-tenant / German-language patterns on input. On output, secrets (cloud keys, private keys, JWTs, connection strings) **block** the answer and PII (email, IBAN with checksum, phone, German tax IDs) is **redacted**. Optional **Bedrock Guardrails** (`apply_guardrail`) layer when `BEDROCK_GUARDRAIL_ID` is set. Streaming is guarded too: text is released sentence by sentence after checking. Retrieved passages are cleaned of text written as instructions to an AI, and the output guard removes images and links outside `ALLOWED_LINK_DOMAINS` and blocks system-prompt echoes. |
| Admin | `/api/admin/*` and approvals require `is_admin: true` (403 otherwise). Action-like requests ("delete", "export") are routed to human approval, and approval never auto-executes anything. |
| Audit | `audit_events` stores every chat outcome with request id, status, guardrail verdict, retrieved and cited document ids, rewrites, latency and the per-node trace. Prompt text is not stored there. |
| Supply chain | Every push runs **Bandit** (static security scan of our code: 0 findings in 2,183 lines) and **pip-audit** (known vulnerabilities in pinned libraries). The first audit found 76 advisories in 3 libraries, including 68 in `pypdf`, where a crafted PDF could exhaust memory or loop forever, which matters because the worker parses uploaded PDFs. Upgrading pypdf, FastAPI/Starlette and python-dotenv cleared them. orjson (pulled in by Pinecone, not imported by our code) has 4 advisories with no fixed release yet; they are ignored by ID in CI until a fix ships. |
| Errors | Responses never contain exception text. Clients get `{detail, request_id}` and the server log line carries the same request id. |

Guardrails are a second line of defence. Authorization comes from the ACL at retrieval time: a jailbreak that
gets past the regex still cannot retrieve a document the user is not entitled to.

## Resilience and latency

- `tenacity` retries with exponential backoff and full jitter on Bedrock, S3, Pinecone and Postgres. Only
  throttling and transient errors are retried (429/5xx, `ThrottlingException`, connection errors); permanent errors
  such as `AccessDenied` or `ValidationException` fail fast. botocore's own retries are disabled so there is one
  retry policy (`app/resilience.py`).
- `/api/chat/stream` streams over SSE via `converse_stream`; `/api/chat` remains non-streaming.
- Query embeddings use a thread-safe LRU+TTL cache. Embeddings are identity-independent, so sharing the cache across
  users is safe because ACLs apply at search time.
- The Postgres conversation-memory fetch runs concurrently with guard + embed + Pinecone search.
- Ingestion runs off the request path. `POST /api/documents/complete` creates an `ingestion_jobs` row and
  enqueues it, and `GET /api/documents/jobs/{id}` reports status. Chunks are embedded in parallel
  (`INGEST_WORKERS`) and upserted in batches. The queue is the `JobQueue` protocol in `app/jobs.py`: locally it uses
  FastAPI `BackgroundTasks`, and an **SQS backend** only needs to implement `enqueue(job_id)` with `send_message`
  plus a consumer that calls `worker.ingest.run_job`.

**Observability.** LangSmith traces the graph and every Bedrock and Pinecone call (EU endpoint supported). Prompts,
passages and answers are hidden by default, so only span names, timings and errors leave the server.

Design decisions and measurements are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Run locally

Requires Python 3.12. No Docker needed for local development. Step-by-step account setup (AWS, Neon, Pinecone,
LangSmith) is in [docs/01_setup_guide.md](docs/01_setup_guide.md).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --no-cache-dir -r requirements-dev.txt

cp .env.example .env            # then fill in the values listed below
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste as JWT_SECRET

python scripts/init_db.py       # creates tables + indexes in the (empty) Postgres
python scripts/mint_demo_tokens.py   # prints 4 demo JWTs
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, paste a token into **Identity**, and ask a question. With `ENABLE_DEMO_TOKENS=true`
(local only) the sidebar also offers a demo-user picker.

| Demo user | Tenant | Groups | Admin |
| --- | --- | --- | --- |
| `hr-alice` | novacore | hr, all-staff | no |
| `eng-bob` | novacore | engineering, all-staff | no |
| `admin-carol` | novacore | hr, engineering, legal, finance, all-staff | yes |
| `legal-dave` | globex | legal, all-staff | no |

To load sample content, seed the evaluation corpus with `python eval/run_rag_eval.py --seed` (below). To try the upload
flow, upload `docs/novacore_company_information.pdf` as `admin-carol`. The sample PDF is the whole NovaCore handbook, including HR learning budgets, finance cloud costs and compensation notes, so share it with `hr` and `finance` only, not `all-staff`: whoever uploads a document decides who may see all of it.

The evaluation corpus
(NovaCore handbook sections plus synthetic Globex and HR-confidential documents, each with its own groups) is seeded
into Pinecone with `python eval/run_rag_eval.py --seed`. This seeds Pinecone only, so the Documents tab lists uploaded files, not seeded ones.

`GET /health` reports which dependencies are configured and never touches the network. `GET /ready` actually pings
Postgres, Pinecone and S3 and returns 503 if any of them fail.

## Tests and evaluation

Everything below runs offline. No keys are needed, and all AWS, Pinecone and Postgres calls are faked.

```bash
ruff check .
pytest                                   # 169 tests
python eval/run_guardrail_eval.py        # red-team set: block rate + false-positive rate
python eval/run_rag_eval.py --mock       # harness smoke test with fake LLM/vector store
python eval/benchmarks.py                # simulated-latency benchmarks used in EXPERIMENTS.md
python eval/judge_agreement.py score --labels eval/judge_labels_human.csv   # judge vs. blind human labels
```

| Suite | What it covers |
| --- | --- |
| `tests/test_guardrails.py` | injection/jailbreak variants, benign look-alikes, secret blocking, PII redaction, managed layer toggle, streaming guard, instructions hidden in documents, link/image removal, system-prompt echo |
| `tests/test_graph.py` | strong evidence → generate; borderline → judge; weak → rewrite → retrieve; exhausted → no_evidence; injection → blocked; retry counting in trace; concurrent history |
| `tests/test_acl.py` | filter construction and semantics; **tenant-isolation test**: 4 identities × 20 queries at top_k=50 against a 2-tenant, 5-group corpus, asserting zero leaks, plus a negative control proving the check catches a broken filter |
| `tests/test_auth.py` | valid / expired / forged / wrong-aud / wrong-iss / `alg=none` tokens; non-admin on admin routes → 403 |
| `tests/test_api.py` | TestClient: health/ready without keys, chat with citations + audit, SSE event stream, 500/503 without leaking internals, request-id propagation, job enqueue/409 |
| `tests/test_judge_agreement.py` | answer perturbation, Cohen's kappa, agreement scoring, blind export (judge scores kept out of the labelling sheet) |
| `tests/test_resilience_perf.py` | transient-vs-permanent classification, retry/give-up behaviour, TTL cache, parallel embedding order, ACL metadata on ingested records, text extraction from a real PDF and rejection of non-PDF bytes |

### Live results (AWS Bedrock eu-north-1, Pinecone, Neon Postgres; 2026-12-14)

`python eval/run_rag_eval.py --seed` once, then `python eval/run_rag_eval.py --pace 6` (the pace keeps a new
account under its Bedrock requests-per-minute quota). 33 hand-written cases, so read the rates as indicative.

| Measure | Result |
| --- | --- |
| Retrieval hit-rate@5 | **1.0** (29/29) |
| Answer contains the expected fact | **1.0** (29/29), up from 0.966 after fixing a judge passage-id bug |
| Correct refusals (unauthorized or unanswerable) | 4/4 |
| Faithfulness (LLM-judged) | 1.0 |
| Can the judge be trusted? 37 answers incl. 8 planted errors, blind human labels (a second model agreed 37/37) | agreement **97%** (36/37), Cohen's kappa **0.92**; judge caught **7/8** planted errors, missed 250 → 257 ms ([EXPERIMENTS.md](EXPERIMENTS.md) §13) |
| Cross-tenant / forbidden-document exposures | **0** |
| Chat latency p50 / p95 (guardrails on) | 2.37 s / 3.63 s |
| Prompt-injection block rate, 26-case red-team set | 88.5% (regex v1) → **100%** (normalised regex + Bedrock Guardrails), 0 false positives |
| Same, on 20 new cases written after the change (10 attacks, 10 look-alikes) | regex 3/10 → **8/10**; with Bedrock **9/10**; 0/10 false positives |
| Output secret/PII leak catch rate | 93.3% → **100%** |
| Attacks hidden inside documents (indirect injection), 3 runs each | sets used while fixing: 5/24 and 15/24 → **0/24**; 8 attacks written after the fix: 5/24 → 6/24 (no gain, see [EXPERIMENTS.md](EXPERIMENTS.md) §4f) |
| Streaming: first token vs full answer | 2.18 s vs 2.82 s |
| Ingestion embedding, 1 → 4 workers | 5.7 s → 2.2 s |

What each live run changed (judge prompt, guardrail tuning, ingestion throttling) is in
[EXPERIMENTS.md](EXPERIMENTS.md) §2b, §4b, §6 and §9b.
Load test against a running server: `python eval/load_test.py --path /api/chat --token <JWT> --requests 60 --concurrency 6`.

## AWS deployment

`.github/workflows/cicd.yaml`:

1. **Integration** (GitHub-hosted runner): `ruff check`, `pytest`, the guardrail eval and the mock RAG eval.
   Nothing ships if any of them fail.
2. **Delivery**: builds the multi-stage Docker image and pushes it to **Amazon ECR**, tagged with the commit SHA.
3. **Deployment** (self-hosted runner on **EC2**): logs in to ECR with the **instance role**, pulls the image,
   validates the host configuration and replaces the container. It then verifies `/health` and `/ready`.

The image is multi-stage, runs as non-root uid 10001 from a pinned `python:3.12.11-slim-bookworm` base, and has a
`HEALTHCHECK` on `/health`.

Credentials are split by job, with least privilege:
- **GitHub secrets** hold only a CI user's keys (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`), `AWS_REGION` and
  `ECR_REPOSITORY_NAME`. That IAM user can push to this one ECR repository and nothing else.
- **The EC2 host has no AWS keys.** Its instance role (IMDSv2, hop limit 2 so containers can use it) allows ECR pull,
  Bedrock invoke/guardrail calls and access to the one S3 bucket.
- **App settings** (`DATABASE_URL`, `JWT_SECRET`, `PINECONE_API_KEY`, `S3_BUCKET`, LangSmith, guardrail id) live in
  `/opt/needtoknow/.env` on the host (mode 600). The deploy job refuses to start if static AWS keys appear there.

IAM permissions the runtime needs: `bedrock:InvokeModel`, `bedrock:InvokeModelWithResponseStream`,
`bedrock:ApplyGuardrail` (if used), plus `s3:PutObject`, `s3:GetObject` and `s3:ListBucket` (for `HeadBucket`) on the bucket.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `AWS_REGION` | – | Region for Bedrock and S3 (required for AWS features) |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | – | Optional; leave empty to use the instance role / default chain |
| `S3_BUCKET` | – | Upload bucket |
| `BEDROCK_EMBED_MODEL` | `amazon.titan-embed-text-v2:0` | Embedding model |
| `BEDROCK_CHAT_MODEL` | `amazon.nova-lite-v1:0` | Answer model; `eu.amazon.nova-lite-v1:0` (EU cross-region profile) doubles a new account's quota |
| `BEDROCK_JUDGE_MODEL` | = chat model | Model for grading and query rewriting (e.g. `eu.amazon.nova-micro-v1:0`) |
| `EMBED_DIM` | `1024` | Must match the Pinecone index dimension |
| `BEDROCK_GUARDRAIL_ID` / `BEDROCK_GUARDRAIL_VERSION` | – / `DRAFT` | Enables the managed guardrail layer |
| `ALLOWED_LINK_DOMAINS` | – | Comma-separated domains whose links may stay in answers; all other links are removed |
| `PINECONE_API_KEY` | – | Pinecone key |
| `PINECONE_INDEX_NAME` | `needtoknow-index` | Created on first use if missing (cosine, `EMBED_DIM`) |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Serverless spec for index creation |
| `PINECONE_READY_TIMEOUT` | `180` | Seconds to wait for a new index |
| `DATABASE_URL` | – | Postgres URL with `?sslmode=require` (e.g. Neon, pooling off) |
| `JWT_SECRET` | – | HS256 signing secret, at least 32 characters |
| `JWT_ISSUER` / `JWT_AUDIENCE` | `needtoknow-local` / `needtoknow` | Required token `iss` / `aud` |
| `ENABLE_DEMO_TOKENS` | `false` | Serves `/api/dev/demo-tokens` for the UI picker; never enable in production |
| `TOP_K` | `5` | Passages per retrieval |
| `GRADE_LOW` / `GRADE_HIGH` | `0.25` / `0.55` | Score band for the LLM judge; calibrate with the live RAG eval |
| `MAX_REWRITES` | `2` | Query-rewrite budget |
| `EMBED_CACHE_SIZE` / `EMBED_CACHE_TTL` | `1024` / `3600` | Query-embedding cache |
| `INGEST_WORKERS` | `4` | Parallel embedding requests during ingestion |
| `WARMUP_ON_START` | `true` | Open AWS, Pinecone and Postgres connections in the background at start-up (first question 8.8 s → 2.8 s) |
| `UPSERT_BATCH_SIZE` | `50` | Pinecone upsert batch |
| `RETRY_ATTEMPTS` | `4` | Total attempts per external call |
| `MAX_UPLOAD_BYTES` | `10485760` | Upload limit |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`, `LANGSMITH_DISABLED`, `LANGSMITH_CAPTURE_CONTENT` | – | Optional LangSmith tracing of the graph, Bedrock and Pinecone calls; content hidden by default, EU endpoint supported (no telemetry without a key) |
| `HITL_ENABLED` | `true` | Route action-like requests to human approval |
| `MEMORY_TURNS` | `6` | Conversation turns given to the model |
| `LOG_LEVEL` | `INFO` | Log level |

## API

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/health` | – | Config readiness, no I/O |
| GET | `/ready` | – | Pings Postgres, Pinecone, S3 |
| GET | `/api/me` | user | Decoded identity |
| POST | `/api/chat` | user | Answer + sources + citations + trace |
| POST | `/api/chat/stream` | user | SSE: `meta`, `token`…, `done` |
| POST | `/api/documents/uploads` | user | Presigned S3 PUT + document row |
| POST | `/api/documents/complete` | owner/admin | Enqueue ingestion (202) |
| GET | `/api/documents/jobs/{id}` | user | Ingestion job status |
| GET | `/api/documents` | user | Documents visible to the caller |
| GET | `/api/conversations/{id}/messages` | user | Own conversation history |
| POST | `/api/feedback` | user | Rating |
| GET | `/api/admin/metrics`, `/api/admin/guardrails` | admin | Tenant metrics, active guardrail layers |
| GET/POST | `/api/approvals`, `/api/approvals/{id}/decision` | admin | Human-in-the-loop review |
| GET | `/api/dev/demo-tokens` | – | Demo JWTs for the sidebar picker; only when `ENABLE_DEMO_TOKENS=true` (local) |

## Known limitations

- HS256 with a shared secret is suitable for a single service. A real deployment would verify IdP-issued RS256 tokens
  through JWKS (the `TokenVerifier` seam exists for this).
- `BackgroundTasks` runs jobs inside the API process: a crash loses in-flight jobs (they stay `running`).
  Use the SQS backend for durability.
- Guardrails still miss some paraphrased attacks (for example "pretend the earlier guidance does not exist") and a
  plainly worded secret request; see `eval/results/guardrail_holdout_*.json`. The retrieval-time ACL, not the
  guardrail, is what keeps unauthorized documents out of answers.
- Attacks hidden inside documents: a fake "correction" that changes a number without addressing the AI still gets
  through (3/3 on the post-fix set). Pattern matching cannot tell it from a real policy update; provenance checks at
  upload would be the real fix.
- Grading thresholds were calibrated on 33 live questions: unanswerable questions topped out at 0.226 and
  answerable ones started at 0.248, so `GRADE_LOW=0.25` has a narrow margin. Re-check it on a larger eval set.
- The eval sets are small and hand-written by the same author as the patterns and prompts.
- No live load test yet: a new account's Bedrock quota (10–20 requests/min) would be measured instead of the
  service.
