"""LLM access. Structured output with retries and a fallback model."""
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from . import config
from .tools import search_jobs


class StructuredOutputError(RuntimeError):
    pass


def _model(name: str):
    return init_chat_model(name)


def structured_call(schema, system: str, user: str, retries: int = 2):
    """Call the model for a Pydantic `schema`. Retry on malformed output, then try the fallback model."""
    names = [config.LLM_MODEL] * retries
    if config.FALLBACK_LLM_MODEL and config.FALLBACK_LLM_MODEL != config.LLM_MODEL:
        names.append(config.FALLBACK_LLM_MODEL)
    last: Exception | None = None
    for name in names:
        try:
            out = _model(name).with_structured_output(schema).invoke(
                [SystemMessage(system), HumanMessage(user)]
            )
            if isinstance(out, dict):
                out = schema.model_validate(out)
            if out is None:
                raise ValueError("model returned no structured output")
            return out
        except Exception as e:  # malformed output, validation error, transient API error
            last = e
    raise StructuredOutputError(f"{schema.__name__}: {last}") from last


def tool_model():
    """Chat model with the jobs tool bound; the model chooses the calls."""
    return _model(config.LLM_MODEL).bind_tools([search_jobs])
