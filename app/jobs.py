"""Ingestion job queue.

The API only calls `JobQueue.enqueue`. Locally the job runs in FastAPI BackgroundTasks after the response is
sent; an SQS backend would implement the same method with `sqs.send_message(job_id)` and a worker process
would call `worker.ingest.run_job(job_id)` for each received message.
"""

import uuid
from typing import Protocol

from fastapi import BackgroundTasks

from app.db import audit, connection, fetch_one
from app.resilience import resilient


class JobQueue(Protocol):
    def enqueue(self, job_id: str) -> None: ...


class BackgroundTaskQueue:
    def __init__(self, tasks: BackgroundTasks):
        self.tasks = tasks

    def enqueue(self, job_id: str) -> None:
        from worker.ingest import run_job

        self.tasks.add_task(run_job, job_id)


@resilient()
def create_job(tenant: str, document_id: str, actor: str) -> str | None:
    """Inserts a queued job unless one is already queued or running for the document (409 for the caller)."""
    job_id = str(uuid.uuid4())
    with connection() as conn:
        doc = conn.execute(
            "SELECT status FROM documents WHERE id=%s AND tenant_id=%s FOR UPDATE", (document_id, tenant)
        ).fetchone()
        if not doc:
            raise LookupError("document not found")
        active = conn.execute(
            "SELECT id FROM ingestion_jobs WHERE document_id=%s AND status IN ('queued','running')", (document_id,)
        ).fetchone()
        if active:
            return None
        conn.execute(
            "INSERT INTO ingestion_jobs(id, tenant_id, document_id, status) VALUES (%s,%s,%s,'queued')",
            (job_id, tenant, document_id),
        )
        audit(conn, actor, tenant, "ingest_enqueued", {"document_id": document_id, "job_id": job_id})
    return job_id


def get_job(tenant: str, job_id: uuid.UUID) -> dict | None:
    return fetch_one(
        """SELECT id, document_id, status, attempts, error, created_at, updated_at
           FROM ingestion_jobs WHERE id=%s AND tenant_id=%s""",
        (job_id, tenant),
    )
