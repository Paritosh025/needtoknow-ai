import os

from langsmith import utils as ls_utils

from app import observability


def _reset(monkeypatch, **env):
    for k in (
        "LANGSMITH_API_KEY",
        "LANGSMITH_DISABLED",
        "LANGSMITH_CAPTURE_CONTENT",
        "LANGSMITH_HIDE_INPUTS",
        "LANGSMITH_HIDE_OUTPUTS",
        "LANGSMITH_TRACING",
        "LANGSMITH_PROJECT",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("NTK_ENV_FILE", "/nonexistent.env")


def test_tracing_off_without_key(monkeypatch):
    _reset(monkeypatch)
    observability.initialize()
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert ls_utils.tracing_is_enabled() is False


def test_tracing_on_hides_content_by_default(monkeypatch):
    _reset(monkeypatch, LANGSMITH_API_KEY="lsv2_test")
    observability.initialize()
    assert ls_utils.get_env_var("TRACING") == "true"
    assert ls_utils.get_env_var("HIDE_INPUTS") == "true"
    assert ls_utils.get_env_var("HIDE_OUTPUTS") == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "needtoknow"
    _reset(monkeypatch)
    observability.initialize()


def test_kill_switch_wins_over_key(monkeypatch):
    _reset(monkeypatch, LANGSMITH_API_KEY="lsv2_test", LANGSMITH_DISABLED="true")
    observability.initialize()
    assert ls_utils.get_env_var("TRACING") == "false"


def test_trace_keeps_function_behaviour(monkeypatch):
    _reset(monkeypatch)
    observability.initialize()

    @observability.trace("unit", run_type="tool")
    def add(a, b):
        return a + b

    assert add(2, 3) == 5
