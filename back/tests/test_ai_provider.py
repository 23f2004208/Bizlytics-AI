"""AI provider abstraction: the HTTP each provider is sent, and how its answers and errors are read.

The fake servers below answer in the shapes documented by each provider (Ollama's
``/api/chat``, OpenAI's ``/chat/completions``, Hugging Face's router) — see the README
for the references. No test touches the network.
"""

from __future__ import annotations

import json
import logging

import httpx2
import pytest
from cryptography.fernet import Fernet

from app.core.config import Settings
from app.services.ai_provider import (
    AIProviderError,
    HuggingFaceProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_provider,
    parse_json_object,
)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
REPLY = '{"answer": "Revenue was 14.2% higher."}'
SECRET = "sk-test-1234567890-secret"


class Server:
    """Records requests and answers with a scripted list of (status, body) replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx2.Response(status, json=body) if isinstance(body, (dict, list)) else httpx2.Response(status, text=body)

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self)

    def body(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)


def ollama_ok(content: str = REPLY, **extra) -> tuple[int, dict]:
    return 200, {
        "model": "mistral", "created_at": "2026-10-08T10:00:00Z", "message": {"role": "assistant", "content": content},
        "done": True, "done_reason": "stop", "prompt_eval_count": 900, "eval_count": 40, **extra,
    }  # fmt: skip


def openai_ok(content: str | None = REPLY, finish_reason: str = "stop") -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-1", "object": "chat.completion", "model": "some-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "refusal": None},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29},
    }  # fmt: skip


def error_kind(provider, **kwargs) -> str:
    with pytest.raises(AIProviderError) as raised:
        provider.complete("system", "user", **kwargs)
    return raised.value.kind


class TestOllama:
    def test_the_chat_request_follows_the_documented_api(self):
        server = Server(ollama_ok())
        provider = OllamaProvider("mistral", context_tokens=8192, transport=server.transport)
        assert provider.complete("You are Bizlytics.", "Evidence…", schema=SCHEMA, max_output_tokens=300) == REPLY

        request = server.requests[0]
        assert (request.method, str(request.url)) == ("POST", "http://localhost:11434/api/chat")
        assert "authorization" not in request.headers  # a local server needs no key
        assert server.body() == {
            "model": "mistral",
            "messages": [{"role": "system", "content": "You are Bizlytics."}, {"role": "user", "content": "Evidence…"}],
            "stream": False,  # one JSON object, not a stream of chunks
            "format": SCHEMA,  # structured output
            "think": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 300},
        }

    def test_without_a_schema_plain_json_mode_is_requested(self):
        server = Server(ollama_ok())
        OllamaProvider("mistral", transport=server.transport).complete("s", "u")
        assert server.body()["format"] == "json"

    def test_a_remote_ollama_can_be_configured(self):
        server = Server(ollama_ok())
        OllamaProvider("mistral", base_url="http://ollama.internal:11434/", transport=server.transport).complete("s", "u")
        assert str(server.requests[0].url) == "http://ollama.internal:11434/api/chat"

    @pytest.mark.parametrize(
        ("reply", "kind"),
        [
            ((404, {"error": "model 'nope' not found"}), "not_found"),
            ((500, {"error": "llama-server reported out-of-memory during startup"}), "server_error"),
            ((429, {"error": "too many requests"}), "rate_limited"),
            ((400, {"error": "\"mistral\" does not support thinking"}), "bad_response"),
            ((200, "<html>proxy error</html>"), "bad_response"),
            ((200, {"error": "something went wrong mid-generation"}), "bad_response"),
            (ollama_ok(content=""), "bad_response"),
            (ollama_ok(done_reason="length"), "truncated"),
            # prompt + reply filled the context window: the start of the prompt (the rules) may have been dropped
            (ollama_ok(prompt_eval_count=8150, eval_count=42), "truncated"),
            (httpx2.ConnectError("connection refused"), "unreachable"),
            (httpx2.ReadTimeout("timed out"), "timeout"),
        ],
    )
    def test_failures_are_classified(self, reply, kind):
        assert error_kind(OllamaProvider("mistral", context_tokens=8192, transport=Server(reply).transport)) == kind


class TestOpenAICompatible:
    def test_the_chat_completions_request_follows_the_documented_api(self):
        server = Server(openai_ok())
        provider = OpenAICompatibleProvider("gpt-some-model", api_key=SECRET, transport=server.transport)
        assert provider.complete("You are Bizlytics.", "Evidence…", schema=SCHEMA) == REPLY

        request = server.requests[0]
        assert (request.method, str(request.url)) == ("POST", "https://api.openai.com/v1/chat/completions")
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        assert server.body() == {
            "model": "gpt-some-model",
            "messages": [{"role": "system", "content": "You are Bizlytics."}, {"role": "user", "content": "Evidence…"}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        # Neither spelling of the token limit is sent: each is rejected by some compatible server.
        assert not {"max_tokens", "max_completion_tokens"} & server.body().keys()

    def test_another_compatible_server_and_no_key(self):
        server = Server(openai_ok())
        provider = OpenAICompatibleProvider("local-model", api_key=None, base_url="http://localhost:1234/v1/", transport=server.transport)
        provider.complete("s", "u")
        assert str(server.requests[0].url) == "http://localhost:1234/v1/chat/completions"
        assert "authorization" not in server.requests[0].headers

    @pytest.mark.parametrize("parameter", ["temperature", "response_format"])
    def test_an_optional_parameter_the_server_rejects_is_dropped_and_the_request_repeated(self, parameter):
        refusal = {"error": {"message": f"Unsupported parameter: '{parameter}' is not supported with this model.",
                             "type": "invalid_request_error", "param": parameter, "code": "unsupported_parameter"}}  # fmt: skip
        server = Server((400, refusal), openai_ok())
        assert OpenAICompatibleProvider("reasoning-model", api_key=SECRET, transport=server.transport).complete("s", "u") == REPLY
        assert parameter in server.body(0) and parameter not in server.body(1)
        assert len(server.requests) == 2

    def test_both_optional_parameters_can_be_dropped_in_turn(self):
        def refuse(parameter):
            return 400, {"error": {"message": f"'{parameter}' is not supported", "type": "invalid_request_error"}}

        server = Server(refuse("temperature"), refuse("response_format"), openai_ok())
        OpenAICompatibleProvider("m", api_key=SECRET, transport=server.transport).complete("s", "u")
        assert set(server.body()) == {"model", "messages"}

    @pytest.mark.parametrize(
        ("reply", "kind"),
        [
            ((401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"}}), "auth"),
            ((403, {"error": {"message": "Country not supported"}}), "auth"),
            ((404, {"error": {"message": "The model `nope` does not exist", "code": "model_not_found"}}), "not_found"),
            ((429, {"error": {"message": "Rate limit reached", "type": "rate_limit_error"}}), "rate_limited"),
            ((400, {"error": {"message": "messages: field required"}}), "bad_response"),
            ((503, {"error": {"message": "The engine is overloaded", "code": "server_is_overloaded"}}), "server_error"),
            ((401, "<html><body>Unauthorized</body></html>"), "auth"),  # an error page instead of JSON
            ((401, {"error": "Invalid username or password."}), "auth"),  # "error" as a plain string
            ((200, {"error": {"code": 502, "message": "Upstream provider failed"}}), "bad_response"),  # failure in a 200
            ((200, {"choices": []}), "bad_response"),
            (openai_ok(content=None), "bad_response"),  # a refusal has no content
            (openai_ok(content="   "), "bad_response"),
            (openai_ok(finish_reason="length"), "truncated"),
            ((200, "not json at all"), "bad_response"),
            (httpx2.ConnectError("dns failure"), "unreachable"),
            (httpx2.ConnectTimeout("timed out"), "timeout"),
        ],
    )
    def test_failures_are_classified(self, reply, kind):
        assert error_kind(OpenAICompatibleProvider("m", api_key=SECRET, transport=Server(reply).transport)) == kind

    def test_the_api_key_never_reaches_an_error_or_the_log(self, caplog):
        server = Server((401, {"error": {"message": f"Incorrect API key provided: {SECRET[:6]}***"}}))
        provider = OpenAICompatibleProvider("m", api_key=SECRET, transport=server.transport)
        with caplog.at_level(logging.DEBUG), pytest.raises(AIProviderError) as raised:
            provider.complete("s", "u")
        assert SECRET not in str(raised.value) and SECRET not in raised.value.detail and SECRET not in caplog.text
        assert SECRET not in raised.value.user_message
        assert raised.value.user_message == "The language model rejected the configured API key."

    def test_what_the_user_is_told_never_includes_the_providers_own_message(self):
        server = Server((500, {"error": {"message": "Traceback (most recent call last): File /srv/app.py line 3"}}))
        with pytest.raises(AIProviderError) as raised:
            OpenAICompatibleProvider("m", api_key=SECRET, transport=server.transport).complete("s", "u")
        assert raised.value.user_message == "The language model's server reported an error."
        assert "Traceback" in raised.value.detail  # kept for the server log


class TestHuggingFace:
    def test_it_uses_the_inference_providers_router(self):
        server = Server(openai_ok())
        provider = HuggingFaceProvider("openai/gpt-oss-120b:fastest", api_key="hf_token", transport=server.transport)
        assert provider.complete("s", "u") == REPLY
        assert str(server.requests[0].url) == "https://router.huggingface.co/v1/chat/completions"
        assert server.requests[0].headers["authorization"] == "Bearer hf_token"
        assert server.body()["model"] == "openai/gpt-oss-120b:fastest"
        assert provider.name == "huggingface"


class TestConfiguration:
    base = {"_env_file": None, "jwt_secret_key": "x" * 48, "token_encryption_key": Fernet.generate_key().decode()}

    def test_no_provider_by_default(self):
        assert build_provider(Settings(**self.base)) is None

    def test_each_provider_is_built_from_the_environment_settings(self):
        ollama = build_provider(Settings(**self.base, ai_provider="ollama", ai_model="mistral", ai_context_tokens=4096))
        assert isinstance(ollama, OllamaProvider)
        assert (ollama.name, ollama.model, ollama.base_url, ollama.context_tokens) == ("ollama", "mistral", "http://localhost:11434", 4096)

        openai = build_provider(Settings(**self.base, ai_provider="openai", ai_model="some-model", ai_api_key=SECRET))
        assert type(openai) is OpenAICompatibleProvider
        assert (openai.name, openai.model, openai.base_url) == ("openai", "some-model", "https://api.openai.com/v1")

        groq = build_provider(Settings(**self.base, ai_provider="openai", ai_model="llama", ai_api_key=SECRET,
                                       ai_base_url="https://api.groq.com/openai/v1"))  # fmt: skip
        assert groq.base_url == "https://api.groq.com/openai/v1"

        hugging_face = build_provider(Settings(**self.base, ai_provider="huggingface", ai_model="org/model", ai_api_key="hf_x"))
        assert isinstance(hugging_face, HuggingFaceProvider)
        assert hugging_face.base_url == "https://router.huggingface.co/v1"

    def test_the_configured_key_and_timeout_are_used(self):
        server = Server(openai_ok())
        settings = Settings(**self.base, ai_provider="openai", ai_model="m", ai_api_key=SECRET, ai_timeout_seconds=45)
        provider = build_provider(settings, transport=server.transport)
        provider.complete("s", "u")
        assert server.requests[0].headers["authorization"] == f"Bearer {SECRET}"
        assert provider._timeout.read == 45

    def test_nothing_in_the_code_names_a_model_or_a_key(self):
        """Models and keys come from configuration only."""
        import inspect

        import app.services.ai_provider as module

        source = inspect.getsource(module)
        assert "sk-" not in source and "hf_" not in source.replace("hf_…", "")
        signature = inspect.signature(OpenAICompatibleProvider.__init__)
        assert signature.parameters["model"].default is inspect.Parameter.empty  # no default model


class TestParsingReplies:
    @pytest.mark.parametrize(
        "text",
        [
            '{"answer": "ok"}',
            '  {"answer": "ok"}\n',
            '```json\n{"answer": "ok"}\n```',
            'Here is the JSON you asked for:\n{"answer": "ok"}\nLet me know if you need more.',
        ],
    )
    def test_a_json_object_is_found_inside_the_reply(self, text):
        assert parse_json_object(text) == {"answer": "ok"}

    @pytest.mark.parametrize("text", ["", "I cannot answer that.", '["a", "b"]', '{"answer": "ok"', "{not json}", "42"])
    def test_anything_else_is_a_bad_response(self, text):
        with pytest.raises(AIProviderError) as raised:
            parse_json_object(text)
        assert raised.value.kind == "bad_response"
