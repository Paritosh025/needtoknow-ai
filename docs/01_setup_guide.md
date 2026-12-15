# NeedToKnow: setup guide

How to run NeedToKnow on your own machine against real AWS, Pinecone, Neon Postgres and LangSmith accounts.
For the design itself, see [02_architecture.md](02_architecture.md).

**Time:** about 30 minutes, most of it in the AWS console.
**Cost:** Neon, Pinecone and LangSmith free tiers are enough. Bedrock bills per call; a demo session costs cents.

Names used below (change the suffix to your own):

| Resource | Name |
| --- | --- |
| S3 bucket | `needtoknow-docs-<yourname>` (bucket names are global) |
| IAM user | `needtoknow-local` |
| Neon database | `needtoknow` |
| Pinecone index | `needtoknow-index` (created automatically) |
| LangSmith project | `needtoknow` |

---

## 1. Python environment

Python 3.12 is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-dev.txt
cp .env.example .env
```

Everything you configure below goes into `.env`. Never commit it, and never paste its values into a chat or ticket.

## 2. AWS: Bedrock, S3 and an access key

Use one region for everything. The examples use **`eu-central-1` (Frankfurt)**, which keeps document data in the EU.

### 2.1 Bedrock model access

1. Open the Bedrock console in your region → **Model access**.
2. Request access to **Titan Text Embeddings V2** (`amazon.titan-embed-text-v2:0`) and **Nova Lite**
   (`amazon.nova-lite-v1:0`). Approval is usually immediate.
3. Some EU regions only serve Nova through a cross-region inference profile. If a chat call fails with
   `ValidationException` about on-demand throughput, set `BEDROCK_CHAT_MODEL=eu.amazon.nova-lite-v1:0`.

Titan V2 produces **1024-dimensional** vectors, which is why `EMBED_DIM=1024`.

### 2.2 S3 bucket

1. S3 → **Create bucket** → name `needtoknow-docs-<yourname>`, same region.
2. Keep **Block all public access** on and default encryption enabled.
3. Browser uploads use presigned PUT URLs, so the bucket needs CORS. Under **Permissions → CORS**, paste:

```json
[
  {
    "AllowedHeaders": ["*"],
    "AllowedMethods": ["PUT"],
    "AllowedOrigins": ["http://127.0.0.1:8000", "http://localhost:8000"],
    "ExposeHeaders": ["ETag"],
    "MaxAgeSeconds": 3000
  }
]
```

Add your deployed origin later if you host the app elsewhere.

### 2.3 IAM user and access key

1. IAM → **Users → Create user** `needtoknow-local` (no console access).
2. For a demo, attach `AmazonBedrockFullAccess` and `AmazonS3FullAccess`. For anything beyond a demo, replace them
   with a policy that allows only `bedrock:InvokeModel`, `bedrock:InvokeModelWithResponseStream`,
   `bedrock:ApplyGuardrail` (if used), and `s3:PutObject`, `s3:GetObject`, `s3:ListBucket` on your bucket.
3. **Security credentials → Create access key → Local code**.

```dotenv
AWS_REGION=eu-central-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
S3_BUCKET=needtoknow-docs-<yourname>
```

Leave the key pair empty on EC2 to use the instance role instead.

### 2.4 Optional: Bedrock Guardrails

Create a guardrail in the Bedrock console and set `BEDROCK_GUARDRAIL_ID` and `BEDROCK_GUARDRAIL_VERSION` (publish a
numbered version; `DRAFT` changes under you). Without it, the regex guardrail layer runs alone.

Settings that measured well on the red-team and RAG eval sets (EXPERIMENTS.md §4b):
- Prompt attacks: input **HIGH**.
- Hate, insults, sexual, violence, misconduct: **LOW**. At MEDIUM, MISCONDUCT blocked normal security questions.
- Sensitive information: block AWS access key, AWS secret key and card numbers. Do **not** enable the PASSWORD
  detector: it flagged ordinary words such as "password manager". The regex layer handles real password leaks.

## 3. PostgreSQL (Neon)

Neon's free tier suits a demo that must still work months later: an idle database suspends and wakes on the next
connection instead of being deleted. (Render's free Postgres is deleted after 30 days.) Any Postgres works.

1. Neon console → your project → **Databases → New database**, name `needtoknow`.
2. **Connect** → choose the database, turn **connection pooling off**, and copy the connection string.
3. Paste it into `.env`. It already ends in `?sslmode=require`:

```dotenv
DATABASE_URL=postgresql://<user>:<password>@<endpoint>.<region>.aws.neon.tech/needtoknow?sslmode=require
```

Each request opens its own connection (`app/db.py`) with retries, so the first request after Neon wakes up still
succeeds.

4. Create the tables (safe to rerun):

```bash
python scripts/init_db.py
# SUCCESS: database '...' initialized; verified 6 tables.
```

The six tables are `documents`, `ingestion_jobs`, `feedback`, `audit_events`, `approvals` and `chat_messages`.
If `/ready` reports Postgres as down, check the URL and that the Neon project is not over its free quota.

### Optional: browse the database in VS Code (SQLTools)

1. Install the **SQLTools** extension and the **SQLTools PostgreSQL/Cockroach Driver**.
2. SQLTools sidebar → **Add New Connection → PostgreSQL**.
3. Fill in host, port `5432`, database and username from the Neon **Connect** dialog, choose
   **Ask on connect** for the password, and enable **SSL (require)**.
4. Connect and run, for example, `SELECT action, count(*) FROM audit_events GROUP BY action;`.

## 4. Pinecone

1. Pinecone console → **API keys → Create** and copy the key.
2. Do **not** create an index by hand. On first use the app creates `needtoknow-index`: dense, 1024 dimensions,
   cosine, serverless `aws / us-east-1` (the free Starter plan's region).

```dotenv
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=needtoknow-index
```

Each tenant gets its own namespace (`tenant-<id>`) inside the index.

## 5. LangSmith (optional)

1. Create an API key in LangSmith (Settings → API Keys).
2. If your LangSmith URL starts with `eu.`, your account is in the EU region and needs the EU endpoint.

```dotenv
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=needtoknow
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # leave empty for US accounts
LANGSMITH_CAPTURE_CONTENT=false                          # prompts, passages and answers stay on the server
```

A `403 Forbidden` from LangSmith almost always means the key and the endpoint region do not match.

## 6. JWT secret and demo users

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste as JWT_SECRET
```

```dotenv
JWT_SECRET=...            # at least 32 characters
ENABLE_DEMO_TOKENS=true   # local only: lets the UI pick a demo user
```

Print signed demo tokens (default lifetime 8 hours):

```bash
python scripts/mint_demo_tokens.py
```

| Demo user | Tenant | Groups | Admin |
| --- | --- | --- | --- |
| `hr-alice` | novacore | hr, all-staff | no |
| `eng-bob` | novacore | engineering, all-staff | no |
| `admin-carol` | novacore | hr, engineering, legal, finance, all-staff | yes |
| `legal-dave` | globex | legal, all-staff | no |

## 7. Run it

```bash
uvicorn app.main:app --reload
```

1. Open <http://127.0.0.1:8000>, pick a demo user (or paste a token under **Identity**).
2. As `admin-carol`, upload `docs/novacore_company_information.pdf` and share it with `hr` and `finance`. The sample PDF is the whole NovaCore handbook, including HR learning budgets, finance cloud costs and compensation notes, so share it with `hr` and `finance` only, not `all-staff`: whoever uploads a document decides who may see all of it.
3. Wait for the ingestion job to finish, then ask a question about it.
4. Switch to `legal-dave` (tenant globex) and ask the same question: he must get no answer from NovaCore's document.

Health checks:

| URL | Meaning |
| --- | --- |
| `GET /health` | Which settings are configured. No network calls. |
| `GET /ready` | Pings Postgres, Pinecone and S3; 503 if any fail. |

To load the evaluation corpus into Pinecone instead: `python eval/run_rag_eval.py --seed`.

## 8. Tests and evaluations

Offline, no keys needed:

```bash
ruff check .
pytest                                   # 122 tests
python eval/run_guardrail_eval.py        # red-team block rate and false-positive rate
python eval/run_rag_eval.py --mock       # RAG harness with a fake LLM and vector store
python eval/benchmarks.py                # simulated-latency benchmarks
```

Live, with keys (the numbers in [EXPERIMENTS.md](../EXPERIMENTS.md)). `--pace` spaces questions so a new account
stays under its Bedrock requests-per-minute quota:

```bash
python eval/run_rag_eval.py --seed --pace 6     # --seed only the first time
python eval/run_guardrail_eval.py --managed
python eval/load_test.py --path /api/chat --token <JWT> --requests 60 --concurrency 6
```

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `/ready` 503, Postgres down | Wrong URL or missing `sslmode=require` | Recopy the connection string from Neon (pooling off) |
| `AccessDeniedException` from Bedrock | Model access not granted in this region | Bedrock → Model access, request Titan V2 and Nova Lite |
| `ValidationException` about on-demand throughput | Region serves this model only through an inference profile | Use the `eu.` id, e.g. `eu.amazon.nova-micro-v1:0` |
| `ThrottlingException` | New accounts allow 10–20 Bedrock requests per minute per model | Use the `eu.` cross-region ids (double the quota), `--pace` in evals, or request a quota increase |
| `AccessDeniedException` right after attaching IAM permissions | IAM changes take a few minutes to reach every endpoint | Wait a few minutes and retry |
| Pinecone dimension error | Index created earlier with another dimension | Delete that index in the console, or use a new `PINECONE_INDEX_NAME` |
| Browser upload fails with `Failed to fetch` | S3 bucket CORS missing your origin | Add the exact origin from the address bar to the CORS rule |
| `401` on every request | Token expired, or `JWT_SECRET` / `JWT_ISSUER` / `JWT_AUDIENCE` changed since minting | Re-run `python scripts/mint_demo_tokens.py` |
| LangSmith `403 Forbidden` | Key and endpoint region mismatch | Set or clear `LANGSMITH_ENDPOINT` to match your account |
| Answer says no evidence found | User's groups do not include the document's groups, or ingestion not finished | Check the Documents tab and the ingestion job status |

## 10. Deploy to AWS (CI/CD)

The live deployment is one EC2 t3.small in `eu-north-1` that also hosts TripPolicy Copilot. Push to `main` and
`.github/workflows/cicd.yaml` tests, builds, pushes to ECR and deploys. One-time setup:

1. **ECR repository** `needtoknow` (scan on push, keep the last 5 images).
2. **CI IAM user** `needtoknow-ci` with push rights on that repository only. Its keys go into the GitHub repo
   secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, plus `AWS_REGION` and `ECR_REPOSITORY_NAME`.
3. **EC2 instance role** with ECR pull, `bedrock:InvokeModel*`, `bedrock:ApplyGuardrail` and access to the one S3
   bucket. Launch with IMDSv2 required and hop limit 2, so the container can use the role.
4. **Security group:** ports 22 and 8000 from your own IP only.
5. **On the host:** Docker, AWS CLI v2, and a GitHub Actions runner registered to the repo with the label
   `needtoknow-ec2`, installed as a service.
6. **`/opt/needtoknow/.env`** (mode 600): your `.env` **without** `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.
   The deploy job refuses to run if static keys are present.

A stopped instance keeps the containers (`--restart unless-stopped`), so starting it again brings the app back
in about two minutes. The public IP changes on each start unless an Elastic IP is attached.
