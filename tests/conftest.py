import os
from pathlib import Path

# Must happen before any app import: tests never read the developer's real .env.
os.environ["NTK_ENV_FILE"] = str(Path(__file__).parent / "does-not-exist.env")
os.environ["WARMUP_ON_START"] = "false"
os.environ["LANGSMITH_DISABLED"] = "true"

import pytest  # noqa: E402

from app import aws  # noqa: E402
from app.auth import DEMO_USERS, Principal  # noqa: E402
from app.config import Settings, settings  # noqa: E402
from app.fakes import FakeIndex, HashEmbedder, load_corpus, seed_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEST_SECRET = "test-secret-" + "x" * 40


@pytest.fixture(autouse=True)
def offline_settings(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setenv("RETRY_ATTEMPTS", "3")
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
    settings.cache_clear()
    aws.client.cache_clear()
    aws._query_cache = None
    yield
    settings.cache_clear()
    aws._query_cache = None


@pytest.fixture
def corpus():
    return load_corpus(ROOT / "eval" / "corpus" / "corpus.jsonl")


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def fake_index(monkeypatch, corpus, embedder):
    index = FakeIndex()
    seed_index(index, corpus, embedder)
    monkeypatch.setattr("app.vector.index", lambda: index)
    return index


@pytest.fixture
def demo_principals():
    return {u["sub"]: Principal(u["sub"], u["tenant"], tuple(u["groups"]), u["is_admin"]) for u in DEMO_USERS}
