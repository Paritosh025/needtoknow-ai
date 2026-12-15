import uuid

from app.config import settings
from app.db import connection, fetch_all
from app.resilience import resilient


def history(tenant: str, subject: str, conversation_id: uuid.UUID) -> list[dict]:
    return fetch_all(
        """SELECT role, content FROM (
               SELECT id, role, content FROM chat_messages
               WHERE tenant_id=%s AND subject=%s AND conversation_id=%s ORDER BY id DESC LIMIT %s
           ) recent ORDER BY id ASC""",
        (tenant, subject, conversation_id, settings().memory_turns * 2),
    )


@resilient()
def save_turn(tenant: str, subject: str, conversation_id: uuid.UUID, question: str, response: str) -> None:
    with connection() as conn:
        conn.execute(
            """INSERT INTO chat_messages(tenant_id, subject, conversation_id, role, content)
               VALUES (%s,%s,%s,'user',%s), (%s,%s,%s,'assistant',%s)""",
            (tenant, subject, conversation_id, question, tenant, subject, conversation_id, response),
        )


def list_messages(tenant: str, subject: str, conversation_id: uuid.UUID) -> list[dict]:
    return fetch_all(
        """SELECT role, content, created_at FROM chat_messages
           WHERE tenant_id=%s AND subject=%s AND conversation_id=%s ORDER BY id ASC LIMIT 100""",
        (tenant, subject, conversation_id),
    )
