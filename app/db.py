import json
from contextlib import contextmanager

from app.config import settings
from app.resilience import DependencyError, resilient


@resilient()
def _connect(url: str):
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(url, row_factory=dict_row, connect_timeout=10)


@contextmanager
def connection():
    url = settings().database_url
    if not url:
        raise DependencyError("database", "DATABASE_URL is not configured")
    with _connect(url) as conn:
        yield conn


@resilient()
def fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    with connection() as conn:
        return conn.execute(sql, params).fetchall()


@resilient()
def fetch_one(sql: str, params: tuple = ()) -> dict | None:
    with connection() as conn:
        return conn.execute(sql, params).fetchone()


def audit(conn, actor: str, tenant: str, action: str, detail: dict) -> None:
    conn.execute(
        "INSERT INTO audit_events (actor, tenant_id, action, detail) VALUES (%s, %s, %s, %s)",
        (actor, tenant, action, json.dumps(detail, default=str)),
    )


@resilient()
def record_audit(actor: str, tenant: str, action: str, detail: dict) -> None:
    with connection() as conn:
        audit(conn, actor, tenant, action, detail)
