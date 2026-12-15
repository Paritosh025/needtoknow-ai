"""Retry policy shared by every external call (Bedrock, S3, Pinecone, Postgres)."""

import logging
from contextvars import ContextVar

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

log = logging.getLogger("needtoknow.retry")

TRANSIENT_AWS_CODES = {
    "ThrottlingException",
    "Throttling",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ServiceUnavailable",
    "InternalServerException",
    "InternalError",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "RequestTimeout",
    "RequestTimeoutException",
    "SlowDown",
    "ProvisionedThroughputExceededException",
}

# Counts retries for the graph node currently executing, so the per-node trace can report them.
retry_counter: ContextVar[list[int] | None] = ContextVar("retry_counter", default=None)


class DependencyError(RuntimeError):
    """An external dependency is missing or failed after retries. Safe to map to 503."""

    def __init__(self, dependency: str, message: str = ""):
        super().__init__(message or f"{dependency} unavailable")
        self.dependency = dependency


def _status(exc: BaseException) -> int | None:
    for attr in ("status", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return None


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, DependencyError):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        from botocore.exceptions import (
            ClientError,
            ConnectionClosedError,
            EndpointConnectionError,
            ReadTimeoutError,
        )

        if isinstance(exc, (EndpointConnectionError, ConnectionClosedError, ReadTimeoutError)):
            return True
        if isinstance(exc, ClientError):
            code = exc.response.get("Error", {}).get("Code", "")
            return code in TRANSIENT_AWS_CODES or (_status(exc) or 0) >= 500
    except ImportError:
        pass
    try:
        import psycopg

        if isinstance(exc, psycopg.OperationalError):
            return True
    except ImportError:
        pass
    status = _status(exc)
    return status == 429 or (status is not None and status >= 500)


def _before_sleep(state) -> None:
    counter = retry_counter.get()
    if counter is not None:
        counter[0] += 1
    log.warning(
        "retrying %s after %s (attempt %d)",
        getattr(state.fn, "__name__", "call"),
        type(state.outcome.exception()).__name__,
        state.attempt_number,
    )


def _stop(state) -> bool:
    from app.config import settings

    return stop_after_attempt(max(1, settings().retry_attempts))(state)


def resilient(max_wait: float = 8.0, attempts: int | None = None, multiplier: float = 0.25):
    """Exponential backoff with full jitter, transient errors only; the original exception is re-raised.

    attempts=None uses RETRY_ATTEMPTS. Background work (ingestion) passes a longer budget, because waiting out a
    per-minute quota is better than failing the job; request-path calls keep the short default.
    """
    return retry(
        retry=retry_if_exception(is_transient),
        wait=wait_random_exponential(multiplier=multiplier, max=max_wait),
        stop=stop_after_attempt(attempts) if attempts else _stop,
        before_sleep=_before_sleep,
        reraise=True,
    )
