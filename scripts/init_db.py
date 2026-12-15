"""Create NeedToKnow tables from infra/schema.sql. Safe to rerun.

Usage (from the project root): python scripts/init_db.py
"""

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "infra" / "schema.sql"
REQUIRED = ("documents", "ingestion_jobs", "feedback", "audit_events", "approvals", "chat_messages")


def main() -> int:
    load_dotenv(ROOT / ".env")
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        print("ERROR: set DATABASE_URL in .env (Render external URL, ending in ?sslmode=require).")
        return 1
    try:
        with psycopg.connect(url, connect_timeout=15) as conn:
            with conn.transaction():
                conn.execute(SCHEMA.read_text(encoding="utf-8"))
            missing = [
                t for t in REQUIRED if conn.execute("SELECT to_regclass(%s)", (f"public.{t}",)).fetchone()[0] is None
            ]
            dbname = conn.execute("SELECT current_database()").fetchone()[0]
        if missing:
            print(f"ERROR: missing tables after init: {', '.join(missing)}")
            return 1
        print(f"SUCCESS: database {dbname!r} initialized; verified {len(REQUIRED)} tables.")
        return 0
    except Exception as exc:
        print(f"ERROR: database initialization failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
