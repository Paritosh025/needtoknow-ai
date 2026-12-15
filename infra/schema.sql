-- Idempotent: safe to rerun. Every table is tenant-scoped and every query filters on tenant_id.

CREATE TABLE IF NOT EXISTS documents (
 id uuid PRIMARY KEY, tenant_id text NOT NULL, title text NOT NULL, owner_sub text NOT NULL,
 allowed_groups text[] NOT NULL, s3_key text NOT NULL UNIQUE,
 status text NOT NULL CHECK(status IN ('pending','processing','ready','failed','retired')),
 current_version integer NOT NULL DEFAULT 1, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_acl_idx ON documents(tenant_id, status);
CREATE INDEX IF NOT EXISTS documents_tenant_created_idx ON documents(tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS documents_groups_gin ON documents USING gin(allowed_groups);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
 id uuid PRIMARY KEY, tenant_id text NOT NULL,
 document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
 status text NOT NULL CHECK(status IN ('queued','running','succeeded','failed')),
 attempts integer NOT NULL DEFAULT 0, error text,
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ingestion_jobs_tenant_idx ON ingestion_jobs(tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS ingestion_jobs_document_idx ON ingestion_jobs(document_id, status);

CREATE TABLE IF NOT EXISTS feedback (
 id bigserial PRIMARY KEY, tenant_id text NOT NULL, actor text NOT NULL,
 rating integer NOT NULL CHECK(rating BETWEEN -1 AND 1), note text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE feedback ADD COLUMN IF NOT EXISTS document_id text;
CREATE INDEX IF NOT EXISTS feedback_tenant_idx ON feedback(tenant_id, rating);

CREATE TABLE IF NOT EXISTS audit_events (
 id bigserial PRIMARY KEY, actor text NOT NULL, tenant_id text NOT NULL,
 action text NOT NULL, detail jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS audit_tenant_time ON audit_events(tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS audit_tenant_action ON audit_events(tenant_id, action);

CREATE TABLE IF NOT EXISTS approvals (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), tenant_id text NOT NULL,
 requester text NOT NULL, question text NOT NULL, status text NOT NULL DEFAULT 'pending',
 reviewer text, created_at timestamptz NOT NULL DEFAULT now(), reviewed_at timestamptz
);
CREATE INDEX IF NOT EXISTS approvals_tenant_idx ON approvals(tenant_id, status);

CREATE TABLE IF NOT EXISTS chat_messages (
 id bigserial PRIMARY KEY,
 tenant_id text NOT NULL,
 conversation_id uuid NOT NULL,
 role text NOT NULL CHECK(role IN ('user','assistant')),
 content text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now()
);
-- Conversations are private to their author, not just to the tenant.
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS subject text NOT NULL DEFAULT '';
DROP INDEX IF EXISTS chat_messages_session_idx;
CREATE INDEX IF NOT EXISTS chat_messages_owner_idx ON chat_messages(tenant_id, subject, conversation_id, id DESC);
