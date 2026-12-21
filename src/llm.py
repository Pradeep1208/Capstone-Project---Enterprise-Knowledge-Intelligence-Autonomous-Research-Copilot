"""Thin wrapper around any OpenAI-compatible chat-completions endpoint.

Works with Groq (default, free tier), OpenAI, Together, Fireworks, the Hugging
Face router, or a local Ollama server (base_url http://localhost:11434/v1).
A LoRA/QLoRA fine-tuned model can be served the same way (vLLM, TGI, Ollama),
so swapping base <-> fine-tuned model is just a change of `LLM_MODEL`/`LLM_BASE_URL`.

Robustness: providers retire model IDs regularly (Groq shut down
llama-3.3-70b-versatile on 16 Aug 2026). If the configured model is rejected,
the client automatically tries the fallback list and remembers the one that works.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from .config import Settings


class LLMError(RuntimeError):
    pass


# tried in order when the configured model no longer exists at a Groq endpoint
GROQ_FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]
_WORKING_MODEL: dict[str, str] = {}   # (base_url|configured model) -> model that worked
_MODEL_ERRORS = ("decommissioned", "model_not_found", "does not exist", "not found", "no longer supported",
                 "invalid model", "unknown model", "not available")


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    log: list = field(default_factory=list)

    def add(self, purpose: str, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.calls += 1
        self.log.append((purpose, prompt, completion))


def explain_error(exc: Exception) -> str:
    """Turn provider errors into a hint the user can act on."""
    msg = str(exc)
    low = msg.lower()
    if "401" in msg or "invalid api key" in low or "invalid_api_key" in low or "unauthorized" in low:
        return ("The API key was rejected (401). Check LLM_API_KEY in .streamlit/secrets.toml – no spaces or "
                "quotes inside the key – and create a new key at https://console.groq.com/keys if needed.")
    if "429" in msg or "rate limit" in low:
        return "Rate limit reached on the free tier. Wait a minute and try again, or choose a smaller model."
    if any(e in low for e in _MODEL_ERRORS):
        return ("The model name is not available at this provider. Set LLM_MODEL to a current model, e.g. "
                "openai/gpt-oss-120b on Groq.")
    if "connection" in low or "timed out" in low or "timeout" in low:
        return "Could not reach the LLM provider (network/proxy/firewall). Check your internet connection."
    return msg[:300]


class LLMClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self._client = None
        self._key = f"{settings.llm_base_url}|{settings.llm_model}"
        self.model = _WORKING_MODEL.get(self._key, settings.llm_model)
        if settings.llm_enabled:
            from openai import OpenAI

            self._client = OpenAI(api_key=settings.llm_api_key.strip(), base_url=settings.llm_base_url or None,
                                  timeout=90, max_retries=2)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    # ---------------------------------------------------------------- internals
    def _candidates(self) -> list[str]:
        models = [self.model]
        if "groq.com" in (self.s.llm_base_url or ""):
            models += [m for m in GROQ_FALLBACK_MODELS if m != self.model]
        return models

    def _params(self, model: str, max_tokens: int, temperature: float) -> dict:
        params = {"model": model, "temperature": temperature, "max_tokens": max_tokens}
        if "gpt-oss" in model:
            # reasoning models spend tokens on hidden reasoning first – keep it short and leave room for the answer
            params["max_tokens"] = max(max_tokens, 1500)
            params["extra_body"] = {"reasoning_effort": "low"}
        return params

    def _call(self, messages: list[dict], max_tokens: int, temperature: float, stream: bool):
        last_exc: Exception | None = None
        for model in self._candidates():
            try:
                kwargs = self._params(model, max_tokens, temperature)
                if stream:
                    kwargs["stream"] = True
                    kwargs["stream_options"] = {"include_usage": True}
                try:
                    resp = self._client.chat.completions.create(messages=messages, **kwargs)
                except Exception as exc:
                    if "extra_body" in kwargs and "reasoning" in str(exc).lower():
                        kwargs.pop("extra_body")  # provider does not support reasoning_effort
                        resp = self._client.chat.completions.create(messages=messages, **kwargs)
                    else:
                        raise
                if model != self.model:
                    _WORKING_MODEL[self._key] = model
                    self.model = model
                return resp
            except Exception as exc:  # try the next model only if the model itself was rejected
                last_exc = exc
                if not any(e in str(exc).lower() for e in _MODEL_ERRORS) and "404" not in str(exc):
                    break
        raise LLMError(explain_error(last_exc)) from last_exc

    # ------------------------------------------------------------------- public
    def complete(self, messages: list[dict], usage: Usage | None = None, purpose: str = "generate",
                 max_tokens: int | None = None, temperature: float | None = None) -> str:
        if not self.enabled:
            raise LLMError("No LLM configured")
        resp = self._call(messages, max_tokens or self.s.llm_max_tokens,
                          self.s.llm_temperature if temperature is None else temperature, stream=False)
        if usage is not None and resp.usage:
            usage.add(purpose, resp.usage.prompt_tokens or 0, resp.usage.completion_tokens or 0)
        return (resp.choices[0].message.content or "").strip()

    def stream(self, messages: list[dict], usage: Usage | None = None) -> Iterator[str]:
        if not self.enabled:
            raise LLMError("No LLM configured")
        stream = self._call(messages, self.s.llm_max_tokens, self.s.llm_temperature, stream=True)
        produced = False
        try:
            for event in stream:
                if getattr(event, "usage", None) and usage is not None:
                    usage.add("generate", event.usage.prompt_tokens or 0, event.usage.completion_tokens or 0)
                if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                    produced = True
                    yield event.choices[0].delta.content
        except Exception as exc:
            raise LLMError(explain_error(exc)) from exc
        if not produced:  # e.g. a reasoning model used the whole token budget
            text = self.complete(messages, usage, "generate-retry", max_tokens=3000)
            if not text:
                raise LLMError("The model returned an empty answer. Try another model.")
            yield text

    def test_connection(self) -> tuple[bool, str]:
        """Small request used by the sidebar 'Test connection' button."""
        if not self.enabled:
            return False, "No API key found. Add LLM_API_KEY to .streamlit/secrets.toml or paste one above."
        try:
            reply = self.complete([{"role": "user", "content": "Reply with the single word: OK"}], max_tokens=20,
                                  temperature=0.0)
            return True, f"Connected · model `{self.model}` replied: {reply[:40]!r}"
        except LLMError as exc:
            return False, str(exc)
