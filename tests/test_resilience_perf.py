import threading

import psycopg
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from app import aws
from app.cache import TTLCache
from app.fakes import HashEmbedder
from app.resilience import DependencyError, is_transient, resilient
from worker.ingest import build_records, chunks


def client_error(code: str, status: int = 400) -> ClientError:
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "Op")


class StatusError(Exception):
    def __init__(self, status):
        self.status = status


@pytest.mark.parametrize(
    "exc,expected",
    [
        (client_error("ThrottlingException"), True),
        (client_error("ServiceUnavailableException", 503), True),
        (client_error("SlowDown", 503), True),
        (client_error("InternalFailure", 500), True),
        (client_error("AccessDeniedException", 403), False),
        (client_error("ValidationException"), False),
        (EndpointConnectionError(endpoint_url="https://bedrock"), True),
        (psycopg.OperationalError("connection refused"), True),
        (psycopg.errors.UniqueViolation("dup"), False),
        (StatusError(429), True),
        (StatusError(503), True),
        (StatusError(404), False),
        (DependencyError("pinecone"), False),
        (ValueError("bad"), False),
        (TimeoutError(), True),
    ],
)
def test_transient_classification(exc, expected):
    assert is_transient(exc) is expected


def test_retries_transient_then_succeeds():
    calls = []

    @resilient()
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise client_error("ThrottlingException")
        return "ok"

    assert flaky() == "ok" and len(calls) == 3


def test_gives_up_after_retry_attempts_and_reraises_original():
    calls = []

    @resilient()
    def always_throttled():
        calls.append(1)
        raise client_error("ThrottlingException")

    with pytest.raises(ClientError):
        always_throttled()
    assert len(calls) == 3  # RETRY_ATTEMPTS=3 in conftest


def test_does_not_retry_permanent_errors():
    calls = []

    @resilient()
    def denied():
        calls.append(1)
        raise client_error("AccessDeniedException", 403)

    with pytest.raises(ClientError):
        denied()
    assert len(calls) == 1


def test_ttl_cache_expiry_and_lru():
    now = [0.0]
    c = TTLCache(maxsize=2, ttl=10, clock=lambda: now[0])
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1
    c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1
    now[0] = 11
    assert c.get("a") is None


def test_query_embedding_cache_avoids_repeat_bedrock_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(aws, "embed_text", lambda t: calls.append(t) or [0.1, 0.2])
    aws.embed_query("What is the Leave policy?")
    aws.embed_query("what is the   leave policy?")
    aws.embed_query("remote work")
    assert len(calls) == 2
    assert aws.query_cache().hits == 1


def test_embed_many_parallel_preserves_order_and_uses_threads():
    threads = set()

    def fake(text):
        threads.add(threading.get_ident())
        return [float(len(text))]

    texts = [str(i) * (i + 1) for i in range(20)]
    out = aws.embed_many(texts, workers=4, embed_fn=fake)
    assert out == [[float(len(t))] for t in texts]
    assert len(threads) > 1


def test_embed_many_waits_out_sustained_throttling(monkeypatch):
    """A throttle that outlasts the request-path retry budget must not fail a background ingestion job."""
    from botocore.exceptions import ClientError

    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky(text):
        calls["n"] += 1
        if calls["n"] <= 5:  # more failures than RETRY_ATTEMPTS
            raise ClientError({"Error": {"Code": "ThrottlingException"}}, "InvokeModel")
        return [1.0]

    assert aws.embed_many(["only chunk"], workers=1, embed_fn=flaky) == [[1.0]]
    assert calls["n"] == 6


def test_build_records_carry_acl_metadata():
    doc = {
        "id": "d1",
        "current_version": 2,
        "tenant_id": "novacore",
        "title": "T",
        "owner_sub": "u",
        "allowed_groups": ["hr"],
    }
    parts = [(1, p) for p in chunks("word " * 700, size=1200, overlap=180)]
    records = build_records(doc, parts, embed_fn=HashEmbedder(dim=8), workers=4)
    assert len(records) == len(parts) == 4
    assert records[0]["id"] == "d1:2:0"
    assert {r["metadata"]["tenant_id"] for r in records} == {"novacore"}
    assert all(r["metadata"]["allowed_groups"] == ["hr"] for r in records)


def test_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(1000))
    parts = list(chunks(text, size=100, overlap=20))
    assert all(len(p) <= 100 for p in parts)
    assert parts[0][-20:] == parts[1][:20]


def test_presigned_upload_url_uses_regional_endpoint(monkeypatch):
    """Global-endpoint URLs get a 307 redirect for new non-us-east-1 buckets, which breaks browser uploads."""
    from urllib.parse import urlparse

    from app.config import settings

    monkeypatch.setenv("AWS_REGION", "eu-north-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLEEXAMPLE00")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example-secret")
    settings.cache_clear()
    aws.client.cache_clear()
    try:
        url = aws.client("s3").generate_presigned_url(
            "put_object", Params={"Bucket": "demo-bucket", "Key": "k"}, ExpiresIn=60
        )
        assert urlparse(url).netloc == "demo-bucket.s3.eu-north-1.amazonaws.com"
        assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in url
    finally:
        settings.cache_clear()
        aws.client.cache_clear()
