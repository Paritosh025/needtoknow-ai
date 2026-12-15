import io
import logging
import sys
from pathlib import Path

from app.aws import client, embed_many
from app.config import settings
from app.db import audit, connection
from app.observability import initialize, trace
from app.resilience import resilient
from app.vector import upsert

log = logging.getLogger("needtoknow.worker")


def parse(blob: bytes, suffix: str) -> list[tuple[int, str]]:
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(blob))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(blob))
        return [(1, "\n".join(p.text for p in doc.paragraphs))]
    return [(1, blob.decode("utf-8"))]


def chunks(text: str, size: int = 1200, overlap: int = 180):
    text = " ".join(text.split())
    pos = 0
    while pos < len(text):
        yield text[pos : pos + size]
        if pos + size >= len(text):
            break
        pos += size - overlap


def build_records(doc: dict, parts: list[tuple[int, str]], embed_fn=None, workers: int | None = None) -> list[dict]:
    vectors = embed_many([text for _, text in parts], workers=workers, embed_fn=embed_fn)
    return [
        {
            "id": f"{doc['id']}:{doc['current_version']}:{i}",
            "values": vec,
            "metadata": {
                "document_id": str(doc["id"]),
                "tenant_id": doc["tenant_id"],
                "title": doc["title"],
                "page": page,
                "text": text,
                "owner_sub": doc["owner_sub"],
                "allowed_groups": list(doc["allowed_groups"]),
            },
        }
        for i, ((page, text), vec) in enumerate(zip(parts, vectors, strict=True))
    ]


@resilient()
def fetch_object(key: str) -> bytes:
    s = settings()
    obj = client("s3").get_object(Bucket=s.s3_bucket, Key=key)
    if obj["ContentLength"] > s.max_upload_bytes:
        raise ValueError("Upload too large")
    blob = obj["Body"].read(s.max_upload_bytes + 1)
    if len(blob) > s.max_upload_bytes:
        raise ValueError("Upload too large")
    return blob


def extract_parts(key: str, blob: bytes) -> list[tuple[int, str]]:
    suffix = Path(key).suffix.lower()
    if suffix == ".pdf" and not blob.startswith(b"%PDF"):
        raise ValueError("Invalid PDF")
    parts = [(page, part) for page, text in parse(blob, suffix) for part in chunks(text)]
    if not parts:
        raise ValueError("No extractable text; scanned PDFs need Textract OCR")
    return parts


@resilient()
def _claim(job_id: str) -> dict | None:
    with connection() as conn:
        job = conn.execute(
            "SELECT * FROM ingestion_jobs WHERE id=%s AND status='queued' FOR UPDATE SKIP LOCKED", (job_id,)
        ).fetchone()
        if not job:
            return None
        doc = conn.execute("SELECT * FROM documents WHERE id=%s FOR UPDATE", (job["document_id"],)).fetchone()
        if not doc or doc["status"] not in ("pending", "failed"):
            conn.execute("UPDATE ingestion_jobs SET status='succeeded', updated_at=now() WHERE id=%s", (job_id,))
            return None
        conn.execute("UPDATE documents SET status='processing' WHERE id=%s", (doc["id"],))
        conn.execute(
            "UPDATE ingestion_jobs SET status='running', attempts=attempts+1, updated_at=now() WHERE id=%s", (job_id,)
        )
        return doc


@trace("ingest_job")
def run_job(job_id: str) -> None:
    doc = _claim(job_id)
    if doc is None:
        return
    s = settings()
    try:
        parts = extract_parts(doc["s3_key"], fetch_object(doc["s3_key"]))
        records = build_records(doc, parts)
        for i in range(0, len(records), s.upsert_batch_size):
            upsert(doc["tenant_id"], records[i : i + s.upsert_batch_size])
        with connection() as conn:
            conn.execute("UPDATE documents SET status='ready' WHERE id=%s", (doc["id"],))
            conn.execute("UPDATE ingestion_jobs SET status='succeeded', updated_at=now() WHERE id=%s", (job_id,))
            audit(
                conn,
                doc["owner_sub"],
                doc["tenant_id"],
                "ingest_ready",
                {"document_id": str(doc["id"]), "job_id": job_id, "chunks": len(parts)},
            )
        log.info("ingested document=%s job=%s chunks=%d", doc["id"], job_id, len(parts))
    except Exception as exc:
        log.exception("ingestion failed job=%s", job_id)
        with connection() as conn:
            conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (doc["id"],))
            # Store the exception class only; messages can contain bucket names or document text.
            conn.execute(
                "UPDATE ingestion_jobs SET status='failed', error=%s, updated_at=now() WHERE id=%s",
                (type(exc).__name__, job_id),
            )


if __name__ == "__main__":
    initialize()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for arg in sys.argv[1:]:
        run_job(arg)
