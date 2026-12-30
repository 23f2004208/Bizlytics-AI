"""Language-model providers behind one small interface.

``AIProvider`` is the only thing the rest of the application knows about a language
model: give it a system prompt and a user prompt, get back the text of a JSON
object. Which model answers is configuration (``AI_PROVIDER``, ``AI_MODEL``,
``AI_API_KEY``, optionally ``AI_BASE_URL``) — nothing here is hardcoded to a vendor,
and no key ever appears in code, logs or responses.

=============  ==============================================================
``ollama``      A local Ollama server: ``POST /api/chat`` (no key).
``openai``      Any OpenAI-compatible chat-completions API: OpenAI itself, or
                another server via ``AI_BASE_URL`` (Groq, OpenRouter, LM Studio…).
``huggingface`` Hugging Face Inference Providers (OpenAI-compatible router).
``none``        No language model: ``build_provider`` returns None and the
                rule-based summariser writes the insights.
=============  ==============================================================

The request and response shapes were checked against each provider's official API
reference on 2026-10-08 (see the README). The clients talk plain HTTP with
``httpx2``, so no vendor SDK has to be installed or kept in step.

A provider only produces text. Whether that text may be shown is decided elsewhere
(``ai_grounding``): nothing a model writes reaches a user without being checked
against the evidence it was given.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, Protocol

import httpx2

from app.core.config import Settings

logger = logging.getLogger("bizlytics.ai.provider")

OLLAMA_BASE_URL = "http://localhost:11434"
OPENAI_BASE_URL = "https://api.openai.com/v1"
HUGGINGFACE_BASE_URL = "https://router.huggingface.co/v1"
CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_OUTPUT_TOKENS = 1500

ErrorKind = Literal[
    "unreachable", "timeout", "auth", "not_found", "rate_limited", "server_error", "bad_response", "truncated"
]

# What the user is told for each kind of failure; the provider's own message is logged, never shown.
ERROR_MESSAGES: dict[str, str] = {
    "unreachable": "The language model could not be reached.",
    "timeout": "The language model took too long to answer.",
    "server_error": "The language model's server reported an error.",
    "auth": "The language model rejected the configured API key.",
    "not_found": "The configured language model was not found.",
    "rate_limited": "The language model is rate-limited right now.",
    "bad_response": "The language model returned an answer that could not be used.",
    "truncated": "The language model's answer was cut off before it finished.",
}


class AIProviderError(Exception):
    """The provider did not produce a usable completion. ``detail`` is for the log only."""

    def __init__(self, kind: ErrorKind, detail: str = ""):
        self.kind: ErrorKind = kind
        self.detail = detail
        super().__init__(f"{kind}: {detail}" if detail else kind)

    @property
    def user_message(self) -> str:
        return ERROR_MESSAGES[self.kind]


class AIProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str:
        """Return the model's reply: the text of one JSON object.

        ``schema`` is a JSON schema for the reply; providers that support structured
        output enforce it, the others are asked for JSON and checked by the caller.
        Raises ``AIProviderError``.
        """
        ...


def _error_text(response: httpx2.Response) -> str:
    """The provider's error message, whatever shape it comes in (string, object or HTML)."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)[:300]
    return str(error if error is not None else body)[:300]


def _kind_for_status(status: int) -> ErrorKind:
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    if status == 429:
        return "rate_limited"
    return "bad_response" if status < 500 else "server_error"


class _HttpProvider:
    """Shared transport: one POST, timeouts and network failures turned into ``AIProviderError``."""

    name: str
    model: str

    def __init__(self, model: str, base_url: str, timeout_seconds: float, transport: httpx2.BaseTransport | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._timeout = httpx2.Timeout(timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS)
        # Tests pass a MockTransport; in production httpx2 uses the network.
        self._transport = transport

    def _post(self, path: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> httpx2.Response:
        try:
            with httpx2.Client(timeout=self._timeout, transport=self._transport) as client:
                return client.post(f"{self.base_url}{path}", json=payload, headers=headers)
        except httpx2.TimeoutException as exc:
            raise AIProviderError("timeout", type(exc).__name__) from exc
        except httpx2.HTTPError as exc:
            raise AIProviderError("unreachable", type(exc).__name__) from exc

    @staticmethod
    def _json(response: httpx2.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise AIProviderError("bad_response", "the response was not JSON") from exc
        if not isinstance(body, dict):
            raise AIProviderError("bad_response", "the response was not a JSON object")
        return body


class OllamaProvider(_HttpProvider):
    """Ollama's native chat endpoint (https://docs.ollama.com/api/chat)."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = OLLAMA_BASE_URL,
        timeout_seconds: float = 120,
        context_tokens: int = 8192,
        transport: httpx2.BaseTransport | None = None,
    ):
        super().__init__(model, base_url, timeout_seconds, transport)
        self.context_tokens = context_tokens

    def complete(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            # A JSON schema constrains the output to that shape; "json" only guarantees valid JSON.
            "format": schema or "json",
            # Reasoning models would otherwise spend the output budget on a separate "thinking" field.
            "think": False,
            "options": {
                "temperature": 0,
                "seed": 0,
                # Ollama's default context (4k tokens) silently cuts off the start of a longer prompt.
                "num_ctx": self.context_tokens,
                "num_predict": max_output_tokens,
            },
        }
        response = self._post("/api/chat", payload)
        if response.status_code != 200:
            raise AIProviderError(_kind_for_status(response.status_code), f"{response.status_code} {_error_text(response)}")
        body = self._json(response)
        if body.get("error"):
            raise AIProviderError("bad_response", str(body["error"])[:300])
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise AIProviderError("bad_response", "the reply had no content")
        if body.get("done_reason") == "length":
            raise AIProviderError("truncated", "the reply reached num_predict")
        used = int(body.get("prompt_eval_count") or 0) + int(body.get("eval_count") or 0)
        if used >= self.context_tokens:
            # The prompt did not fit: its beginning (the rules) may have been dropped.
            raise AIProviderError("truncated", f"prompt and reply used {used} of {self.context_tokens} context tokens")
        return content


class OpenAICompatibleProvider(_HttpProvider):
    """``POST {base_url}/chat/completions`` as defined by OpenAI and mirrored by many other servers.

    Servers differ in the optional parameters they accept (some reasoning models
    refuse ``temperature``; some servers do not implement ``response_format``). When
    a 400 names one of them, the request is repeated once without it — the reply is
    validated by the caller either way.
    """

    name = "openai"
    default_base_url = OPENAI_BASE_URL
    OPTIONAL_PARAMETERS = ("temperature", "response_format")

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None,
        base_url: str | None = None,
        timeout_seconds: float = 120,
        transport: httpx2.BaseTransport | None = None,
    ):
        super().__init__(model, base_url or self.default_base_url, timeout_seconds, transport)
        self._api_key = api_key

    def complete(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str:
        # No token limit is sent: "max_tokens" and "max_completion_tokens" are each rejected by
        # some servers, and the prompts here ask for a short, bounded reply.
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            # JSON mode is the widely implemented form; the prompts always contain the word "JSON".
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        response = self._post("/chat/completions", payload, headers)
        for parameter in self.OPTIONAL_PARAMETERS:
            if response.status_code == 400 and parameter in _error_text(response) and parameter in payload:
                logger.info("%s does not accept %r for %s; retrying without it", self.name, parameter, self.model)
                del payload[parameter]
                response = self._post("/chat/completions", payload, headers)
        if response.status_code != 200:
            raise AIProviderError(_kind_for_status(response.status_code), f"{response.status_code} {_error_text(response)}")

        body = self._json(response)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            # Some gateways report an upstream failure in a 200 response.
            raise AIProviderError("bad_response", _error_text(response) if body.get("error") else "the reply had no choices")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise AIProviderError("bad_response", "the reply had no content (the model may have refused)")
        if choices[0].get("finish_reason") == "length":
            raise AIProviderError("truncated", "the reply reached the model's output limit")
        return content


class HuggingFaceProvider(OpenAICompatibleProvider):
    """Hugging Face Inference Providers: an OpenAI-compatible router; ``AI_MODEL`` is ``org/model[:provider]``."""

    name = "huggingface"
    default_base_url = HUGGINGFACE_BASE_URL


def build_provider(settings: Settings, transport: httpx2.BaseTransport | None = None) -> AIProvider | None:
    """The provider named by ``AI_PROVIDER``, or None when no language model is configured."""
    if settings.ai_provider == "none" or not settings.ai_model:
        return None
    key = settings.ai_api_key.get_secret_value() if settings.ai_api_key else None
    if settings.ai_provider == "ollama":
        return OllamaProvider(
            settings.ai_model,
            base_url=settings.ai_base_url or OLLAMA_BASE_URL,
            timeout_seconds=settings.ai_timeout_seconds,
            context_tokens=settings.ai_context_tokens,
            transport=transport,
        )
    provider_class = HuggingFaceProvider if settings.ai_provider == "huggingface" else OpenAICompatibleProvider
    return provider_class(
        settings.ai_model,
        api_key=key,
        base_url=settings.ai_base_url,
        timeout_seconds=settings.ai_timeout_seconds,
        transport=transport,
    )


def parse_json_object(text: str) -> dict[str, Any]:
    """The JSON object in a model's reply, tolerating code fences or prose around it.

    Raises ``AIProviderError('bad_response')`` when there is no JSON object.
    """
    candidate = text.strip()
    try:
        value = json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise AIProviderError("bad_response", "the reply contained no JSON object") from None
        try:
            value = json.loads(candidate[start : end + 1])
        except ValueError as exc:
            raise AIProviderError("bad_response", "the reply was not valid JSON") from exc
    if not isinstance(value, dict):
        raise AIProviderError("bad_response", "the reply was not a JSON object")
    return value
