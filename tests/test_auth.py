import time

import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import DEMO_USERS, AuthError, mint_token, principal_from_claims, verifier
from app.config import settings
from tests.conftest import TEST_SECRET


def claims(**overrides):
    now = int(time.time())
    base = {
        "sub": "hr-alice",
        "tenant": "novacore",
        "groups": ["hr"],
        "is_admin": False,
        "iss": "needtoknow-local",
        "aud": "needtoknow",
        "iat": now,
        "exp": now + 60,
    }
    return {**base, **overrides}


def test_valid_token_roundtrip():
    token = mint_token("hr-alice", "novacore", ["hr", "all-staff"])
    p = principal_from_claims(verifier().verify(token))
    assert (p.subject, p.tenant, p.groups, p.admin) == ("hr-alice", "novacore", ("all-staff", "hr"), False)


@pytest.mark.parametrize(
    "token_factory",
    [
        lambda: jwt.encode(claims(exp=int(time.time()) - 10), TEST_SECRET, algorithm="HS256"),
        lambda: jwt.encode(claims(), "a-different-secret-that-is-long-enough-1234", algorithm="HS256"),
        lambda: jwt.encode(claims(aud="other-app"), TEST_SECRET, algorithm="HS256"),
        lambda: jwt.encode(claims(iss="evil"), TEST_SECRET, algorithm="HS256"),
        lambda: jwt.encode(claims(), None, algorithm="none"),
        lambda: "not.a.jwt",
    ],
    ids=["expired", "forged", "wrong-audience", "wrong-issuer", "alg-none", "garbage"],
)
def test_rejected_tokens(token_factory):
    with pytest.raises(AuthError):
        verifier().verify(token_factory())


def test_missing_tenant_claim_rejected():
    token = jwt.encode(claims(tenant=""), TEST_SECRET, algorithm="HS256")
    with pytest.raises(AuthError):
        principal_from_claims(verifier().verify(token))


def test_is_admin_must_be_boolean_true():
    token = jwt.encode(claims(is_admin="true"), TEST_SECRET, algorithm="HS256")
    assert principal_from_claims(verifier().verify(token)).admin is False


def test_short_secret_refused(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "short")
    settings.cache_clear()
    with pytest.raises(AuthError):
        verifier()


@pytest.fixture
def client():
    from app.main import app

    return TestClient(app, raise_server_exceptions=False)


def bearer(sub: str) -> dict:
    u = next(u for u in DEMO_USERS if u["sub"] == sub)
    return {"Authorization": "Bearer " + mint_token(u["sub"], u["tenant"], u["groups"], u["is_admin"])}


def test_api_requires_token(client):
    r = client.get("/api/me")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_api_rejects_expired_token(client):
    token = jwt.encode(claims(exp=int(time.time()) - 10), TEST_SECRET, algorithm="HS256")
    r = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and r.json()["detail"] == "Invalid or expired token"


def test_api_me_reflects_claims(client):
    r = client.get("/api/me", headers=bearer("legal-dave"))
    assert r.status_code == 200
    assert r.json() == {
        "subject": "legal-dave",
        "tenant": "globex",
        "groups": ["all-staff", "legal"],
        "is_admin": False,
    }


@pytest.mark.parametrize("path", ["/api/admin/metrics", "/api/admin/guardrails", "/api/approvals"])
def test_non_admin_forbidden_on_admin_routes(client, path):
    r = client.get(path, headers=bearer("eng-bob"))
    assert r.status_code == 403 and r.json()["detail"] == "Admin only"


def test_admin_route_reaches_handler_for_admin(client, monkeypatch):
    monkeypatch.setattr("app.main.fetch_all", lambda sql, params=(): [])
    r = client.get("/api/admin/guardrails", headers=bearer("admin-carol"))
    assert r.status_code == 200
    assert r.json()["layers"] == ["regex"] and r.json()["managed_bedrock_guardrails"] is False


def test_auth_not_configured_is_503(client, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "")
    settings.cache_clear()
    r = client.get("/api/me", headers={"Authorization": "Bearer abc"})
    assert r.status_code == 503
