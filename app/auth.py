"""JWT authentication. The verifier is an interface so an OIDC/JWKS verifier can replace HS256."""

import time
from dataclasses import dataclass, field
from typing import Protocol

import jwt
from fastapi import Depends, HTTPException, Request

from app.config import settings

MIN_SECRET_LEN = 32


@dataclass(frozen=True)
class Principal:
    subject: str
    tenant: str
    groups: tuple[str, ...] = field(default_factory=tuple)
    admin: bool = False


class AuthError(Exception):
    pass


class TokenVerifier(Protocol):
    def verify(self, token: str) -> dict: ...


class HS256Verifier:
    def __init__(self, secret: str, issuer: str, audience: str):
        if len(secret) < MIN_SECRET_LEN:
            raise AuthError("JWT_SECRET is not configured (needs >= 32 characters)")
        self.secret, self.issuer, self.audience = secret, issuer, audience

    def verify(self, token: str) -> dict:
        try:
            return jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                issuer=self.issuer,
                audience=self.audience,
                options={"require": ["sub", "exp", "iss", "aud"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthError(type(exc).__name__) from exc


# An OIDC deployment would implement TokenVerifier with jwt.PyJWKClient(jwks_url) and RS256.
def verifier() -> TokenVerifier:
    s = settings()
    return HS256Verifier(s.jwt_secret, s.jwt_issuer, s.jwt_audience)


def principal_from_claims(claims: dict) -> Principal:
    tenant = claims.get("tenant")
    groups = claims.get("groups", [])
    if not isinstance(tenant, str) or not tenant:
        raise AuthError("missing tenant claim")
    if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
        raise AuthError("groups claim must be a list of strings")
    return Principal(
        subject=str(claims["sub"]),
        tenant=tenant,
        groups=tuple(sorted(set(groups))),
        admin=claims.get("is_admin") is True,
    )


def mint_token(sub: str, tenant: str, groups: list[str], is_admin: bool = False, ttl: int = 8 * 3600) -> str:
    s = settings()
    if len(s.jwt_secret) < MIN_SECRET_LEN:
        raise AuthError("JWT_SECRET is not configured (needs >= 32 characters)")
    now = int(time.time())
    claims = {
        "sub": sub,
        "tenant": tenant,
        "groups": groups,
        "is_admin": is_admin,
        "iss": s.jwt_issuer,
        "aud": s.jwt_audience,
        "iat": now,
        "exp": now + ttl,
    }
    return jwt.encode(claims, s.jwt_secret, algorithm="HS256")


def principal(request: Request) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        p = principal_from_claims(verifier().verify(token.strip()))
    except AuthError as exc:
        if "JWT_SECRET" in str(exc):
            raise HTTPException(503, "Authentication is not configured") from exc
        raise HTTPException(401, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"}) from exc
    request.state.principal = p
    return p


def admin_principal(p: Principal = Depends(principal)) -> Principal:
    if not p.admin:
        raise HTTPException(403, "Admin only")
    return p


DEMO_USERS = [
    {"sub": "hr-alice", "tenant": "novacore", "groups": ["hr", "all-staff"], "is_admin": False},
    {"sub": "eng-bob", "tenant": "novacore", "groups": ["engineering", "all-staff"], "is_admin": False},
    {
        "sub": "admin-carol",
        "tenant": "novacore",
        "groups": ["hr", "engineering", "legal", "finance", "all-staff"],
        "is_admin": True,
    },
    {"sub": "legal-dave", "tenant": "globex", "groups": ["legal", "all-staff"], "is_admin": False},
]
