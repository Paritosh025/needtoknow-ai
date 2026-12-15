import logging
import time
from functools import lru_cache

from app.config import settings
from app.observability import trace
from app.resilience import DependencyError, resilient

log = logging.getLogger("needtoknow.vector")


@lru_cache(maxsize=1)
def index():
    from pinecone import Pinecone, ServerlessSpec

    s = settings()
    if not s.pinecone_api_key:
        raise DependencyError("pinecone", "PINECONE_API_KEY is not configured")
    pc = Pinecone(api_key=s.pinecone_api_key)
    name = s.pinecone_index_name
    describe = resilient()(pc.describe_index)
    try:
        info = describe(name)
    except Exception as exc:
        # Create only on a real 404; auth and network failures must surface.
        if getattr(exc, "status", None) != 404:
            raise
        log.info("Creating Pinecone index %s (dimension=%d, metric=cosine)", name, s.embed_dim)
        try:
            pc.create_index(
                name=name,
                dimension=s.embed_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region),
            )
        except Exception as create_exc:
            if getattr(create_exc, "status", None) != 409:
                raise
        info = describe(name)
    if int(info.dimension) != s.embed_dim:
        raise ValueError(f"Pinecone index {name} has dimension {info.dimension}, expected EMBED_DIM={s.embed_dim}")
    if str(info.metric).lower() != "cosine":
        raise ValueError(f"Pinecone index {name} must use cosine metric, got {info.metric}")
    deadline = time.monotonic() + s.pinecone_ready_timeout
    while not describe(name).status["ready"]:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Pinecone index {name} not ready within {s.pinecone_ready_timeout}s")
        time.sleep(3)
    return pc.Index(name)


def namespace(tenant: str) -> str:
    return "tenant-" + tenant


def acl_filter(principal) -> dict:
    """Metadata filter applied inside the tenant namespace; tenant_id is repeated as defence in depth."""
    return {
        "$and": [
            {"tenant_id": {"$eq": principal.tenant}},
            {
                "$or": [
                    {"allowed_groups": {"$in": sorted(principal.groups)}},
                    {"owner_sub": {"$eq": principal.subject}},
                ]
            },
        ]
    }


@trace("upsert")
@resilient()
def upsert(tenant: str, records: list[dict]) -> None:
    index().upsert(vectors=records, namespace=namespace(tenant))


@trace("search", run_type="retriever")
@resilient()
def search(principal, vector: list[float], top_k: int | None = None) -> list[dict]:
    result = index().query(
        vector=vector,
        top_k=top_k or settings().top_k,
        include_metadata=True,
        namespace=namespace(principal.tenant),
        filter=acl_filter(principal),
    )
    return [{"id": m.id, "score": float(m.score), "metadata": m.metadata or {}} for m in result.matches]


@resilient()
def delete_document(tenant: str, ids: list[str]) -> None:
    if ids:
        index().delete(ids=ids, namespace=namespace(tenant))


@resilient()
def ping() -> None:
    index().describe_index_stats()
