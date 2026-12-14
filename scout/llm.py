"""LLM access. Structured output with retries and a fallback model."""
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from . import config
from .tools import search_jobs


class StructuredOutputError(RuntimeError):
    """Model returned malformed output; callers may degrade gracefully."""


class LLMUnavailableError(RuntimeError):
    """LLM cannot be used at all (missing package, bad key, no credit/quota). Fatal: never degrade silently."""


def _is_fatal(e: Exception) -> bool:
    name = type(e).__name__.lower()
    msg = str(e).lower()
    return (isinstance(e, ImportError) or "authentication" in name or "permissiondenied" in name
            or "notfound" in name or "api_key" in msg or "api key" in msg or "credit balance" in msg
            or "per day" in msg or "perday" in msg)


def _is_rate_limit(e: Exception) -> bool:
    return any(k in str(e).lower() for k in ("429", "rate limit", "resource_exhausted"))


def _model(name: str):
    if name.startswith("openrouter:"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=name.split(":", 1)[1], base_url="https://openrouter.ai/api/v1",
                          api_key=os.getenv("OPENROUTER_API_KEY"))
    return init_chat_model(name)


def structured_call(schema, system: str, user: str, retries: int = 2):
    """Call the model for a Pydantic `schema`. Retry on malformed output, then try the fallback model."""
    names = [config.LLM_MODEL] * retries
    if config.FALLBACK_LLM_MODEL and config.FALLBACK_LLM_MODEL != config.LLM_MODEL:
        names.append(config.FALLBACK_LLM_MODEL)
    last: Exception | None = None
    for name in names:
        try:
            kwargs = ({"method": "json_schema"} if name.startswith("anthropic:")
                      else {"method": "function_calling"} if name.startswith("openrouter:") else {})
            out = _model(name).with_structured_output(schema, **kwargs).invoke(
                [SystemMessage(system), HumanMessage(user)]
            )
            if isinstance(out, dict):
                out = schema.model_validate(out)
            if out is None:
                raise ValueError("model returned no structured output")
            return out
        except Exception as e:
            if _is_fatal(e):
                raise LLMUnavailableError(f"{type(e).__name__}: {e}") from e
            last = e
            if _is_rate_limit(e):
                time.sleep(20)  # per-minute rate limit: wait before retrying
    raise StructuredOutputError(f"{schema.__name__}: {last}") from last


def tool_model():
    """Chat model with the jobs tool bound; the model chooses the calls."""
    try:
        return _model(config.LLM_MODEL).bind_tools([search_jobs])
    except Exception as e:
        if _is_fatal(e):
            raise LLMUnavailableError(f"{type(e).__name__}: {e}") from e
        raise