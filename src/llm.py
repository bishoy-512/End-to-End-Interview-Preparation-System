"""Shared synchronous LLM client for the interview agents."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, TypeVar

import groq
import openai
from dotenv import load_dotenv
from pydantic import BaseModel

log = logging.getLogger(__name__)
Model = TypeVar("Model", bound=BaseModel)
_REQUEST_ERRORS = (groq.APIError, openai.APIError, TimeoutError, ConnectionError)
_CONNECTION_ERRORS = (groq.APIConnectionError, openai.APIConnectionError, TimeoutError, ConnectionError)
_RETRYABLE_STATUSES = {408, 409, 429}


class LLMError(ValueError):
    """Every configured provider failed, including its own retry attempts."""


class ProviderUnavailable(ValueError):
    """A provider has no configured credentials."""


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    client: Callable[[], Any]


@dataclass
class TokenUsage:
    responses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


_usage: dict[tuple[str, str], TokenUsage] = {}
_usage_lock = Lock()


def usage_snapshot() -> dict[tuple[str, str], TokenUsage]:
    """Return a copy of this process's usage counters keyed by provider and model."""
    with _usage_lock:
        return {key: TokenUsage(**vars(total)) for key, total in _usage.items()}


def _record_usage(provider: Provider, response: Any) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    prompt = usage.prompt_tokens or 0
    completion = usage.completion_tokens or 0
    total_tokens = usage.total_tokens if usage.total_tokens is not None else prompt + completion
    model = getattr(response, "model", None) or provider.model
    with _usage_lock:
        total = _usage.setdefault((provider.name, model), TokenUsage())
        total.responses += 1
        total.prompt_tokens += prompt
        total.completion_tokens += completion
        total.total_tokens += total_tokens
    log.info("LLM usage provider=%s model=%s prompt=%d completion=%d total=%d",
             provider.name, model, prompt, completion, total_tokens)


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (Path(__file__).with_name("llm_prompts") / f"{name}.txt").read_text(
        encoding="utf-8"
    ).strip()


@lru_cache(maxsize=1)
def get_groq_client() -> groq.Groq:
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ProviderUnavailable("GROQ_API_KEY is missing")
    return groq.Groq(api_key=key, max_retries=0, timeout=30.0)


@lru_cache(maxsize=1)
def get_openai_client() -> openai.OpenAI:
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ProviderUnavailable("OPENAI_API_KEY is missing")
    return openai.OpenAI(api_key=key, max_retries=0, timeout=30.0)


def _content(response: Any) -> str:
    if not response.choices or not response.choices[0].message.content:
        raise ValueError("empty completion")
    return response.choices[0].message.content


def _validate(response: Any, schema: type[Model]) -> Model:
    content = re.sub(r"<think>.*?</think>", "", _content(response), flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL | re.IGNORECASE)
    return schema.model_validate_json(fenced[1] if fenced else content)


class LLMClient:
    def __init__(self, providers: tuple[Provider, ...], *, max_retries: int = 2):
        self.providers = providers
        self.max_retries = max_retries

    def generate(
        self, prompt: str, schema: type[Model], *, system_prompt: str | None = None
    ) -> Model:
        instruction = (
            "Return a single valid JSON object matching this schema:\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        )
        messages = [
            {"role": "system", "content": "\n\n".join(filter(None, [system_prompt, instruction]))},
            {"role": "user", "content": prompt},
        ]
        return self._complete(
            messages, lambda response: _validate(response, schema),
            response_format={"type": "json_object"},
        )

    def complete(self, prompt: str, *, system_prompt: str, max_tokens: int) -> Any:
        """Return a text completion for callers that use the SDK response object."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        def require_content(response: Any) -> Any:
            _content(response)
            return response

        return self._complete(messages, require_content, max_completion_tokens=max_tokens)

    def _complete(self, messages: list[dict[str, str]], validate: Callable, **options: Any) -> Any:
        failures = []
        for provider in self.providers:
            try:
                client = provider.client()
            except ProviderUnavailable as exc:
                failures.append(str(exc))
                continue

            request_messages = messages
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.chat.completions.create(
                        model=provider.model, messages=request_messages, temperature=0, **options
                    )
                except _REQUEST_ERRORS as exc:
                    status = getattr(exc, "status_code", None)
                    reason = f"HTTP {status}" if status else type(exc).__name__
                    retry = (
                        isinstance(exc, _CONNECTION_ERRORS)
                        or status in _RETRYABLE_STATUSES
                        or (status is not None and status >= 500)
                    )
                    if retry and attempt < self.max_retries:
                        time.sleep(0.25 * 2**attempt)
                else:
                    _record_usage(provider, response)
                    try:
                        return validate(response)
                    except ValueError:
                        reason = "invalid completion"
                        if request_messages is messages and "response_format" in options:
                            request_messages = [
                                *messages,
                                {"role": "user", "content": "Retry with JSON that matches the schema."},
                            ]
                    retry = True

                log.warning("LLM provider=%s model=%s attempt=%d failed: %s",
                            provider.name, provider.model, attempt + 1, reason)
                if not retry:
                    break
            failures.append(f"{provider.name}: {reason}")
        raise LLMError("LLM generation failed (" + "; ".join(failures) + ")")


def configured_client(
    *,
    groq_factory: Callable[[], Any] = get_groq_client,
    groq_model: str | None = None,
) -> LLMClient:
    load_dotenv()
    providers = {
        "groq": Provider("groq", groq_model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                         groq_factory),
        "openai": Provider("openai", os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), get_openai_client),
    }
    order = dict.fromkeys(
        name.strip().lower() for name in os.getenv("LLM_PROVIDERS", "groq,openai").split(",")
        if name.strip()
    )
    if not order or order.keys() - providers.keys():
        raise ValueError("LLM_PROVIDERS must contain groq and/or openai")
    return LLMClient(tuple(providers[name] for name in order))


def generate(prompt: str, schema: type[Model], *, system_prompt: str | None = None) -> Model:
    return configured_client().generate(prompt, schema, system_prompt=system_prompt)
