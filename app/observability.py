"""Optional LangSmith tracing.

Off unless LANGSMITH_API_KEY is set. Inputs and outputs are hidden by default, so prompts, retrieved passages and
answers never leave the server; spans still carry names, timings, errors and nesting. LangGraph traces the graph and
its nodes by itself; trace() adds spans for Bedrock, Pinecone and ingestion calls underneath them.
"""

import logging
import os

from langsmith import traceable
from langsmith import utils as ls_utils

log = logging.getLogger("needtoknow.observability")


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


def initialize() -> None:
    from dotenv import load_dotenv

    load_dotenv(os.getenv("NTK_ENV_FILE", ".env"))
    enabled = bool(os.getenv("LANGSMITH_API_KEY")) and not _flag("LANGSMITH_DISABLED")
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if enabled:
        os.environ.setdefault("LANGSMITH_PROJECT", "needtoknow")
        hide = "false" if _flag("LANGSMITH_CAPTURE_CONTENT") else "true"
        os.environ["LANGSMITH_HIDE_INPUTS"] = hide
        os.environ["LANGSMITH_HIDE_OUTPUTS"] = hide
    ls_utils.get_env_var.cache_clear()  # langsmith caches env lookups; make the values above take effect
    if enabled:
        log.info(
            "LangSmith tracing enabled (project=%s, content captured=%s)",
            os.environ["LANGSMITH_PROJECT"],
            os.environ["LANGSMITH_HIDE_INPUTS"] == "false",
        )
    else:
        log.info("LangSmith tracing disabled (no key or kill switch)")


def trace(name: str, run_type: str = "chain"):
    def decorate(fn):
        return traceable(name=name, run_type=run_type)(fn)

    return decorate
