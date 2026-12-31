"""Tests for the provider-agnostic LLMClient."""

import json

import httpx
import pytest
from pydantic import BaseModel

from pagebird.exceptions import ConfigurationError, ExtractionError, LLMError
from pagebird.llm import LLMClient, parse_json_payload
from pagebird.types import LLMConfig


class SampleOutput(BaseModel):
    title: str
    price: float


def test_parse_json_payload_strips_fences() -> None:
    raw = '```json\n{"title": "Keyboard", "price": 99.5}\n```'
    assert parse_json_payload(raw) == {"title": "Keyboard", "price": 99.5}


def test_parse_json_payload_invalid_raises() -> None:
    with pytest.raises(LLMError):
        parse_json_payload("no json here at all")


def test_llm_client_requires_api_key_for_remote_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))


def test_llm_client_reads_provider_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-secret-key")
    client = LLMClient(LLMConfig(provider="gemini", model="gemini-2.5-flash"))
    assert client.api_key == "env-secret-key"
    client.close()


def test_llm_client_allows_local_ollama_without_key() -> None:
    client = LLMClient(LLMConfig(provider="ollama", model="llama3.2"))
    assert client.base_url == "http://localhost:11434/v1"
    client.close()


def test_llm_client_unknown_provider_raises() -> None:
    with pytest.raises(ConfigurationError):
        LLMClient(LLMConfig(provider="nonexistent", model="m", api_key="k"))


def test_complete_json_validates_schema_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = {
            "choices": [
                {"message": {"content": json.dumps({"title": "Mouse", "price": 49.0})}}
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        }
        return httpx.Response(200, json=body)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(
        LLMConfig(provider="gemini", model="gemini-2.5-flash", api_key="test-key"),
        http_client=http,
    )
    result, p_tok, c_tok = client.complete_json("sys", "user", SampleOutput)
    assert result == SampleOutput(title="Mouse", price=49.0)
    assert p_tok == 120
    assert c_tok == 25


def test_complete_json_retries_on_rate_limit() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limited")
        body = {
            "choices": [
                {"message": {"content": json.dumps({"title": "Hub", "price": 29.0})}}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        }
        return httpx.Response(200, json=body)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(
        LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_retries=2,
            retry_backoff=0.0,
        ),
        http_client=http,
    )
    result, _, _ = client.complete_json("sys", "user", SampleOutput)
    assert result == SampleOutput(title="Hub", price=29.0)
    assert attempts == 2
    assert client.last_retries == 1


def test_complete_json_validation_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [{"message": {"content": json.dumps({"title": "Mouse"})}}],
            "usage": {},
        }
        return httpx.Response(200, json=body)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(
        LLMConfig(provider="openai", model="gpt-4o-mini", api_key="test-key"),
        http_client=http,
    )
    with pytest.raises(ExtractionError):
        client.complete_json("sys", "user", SampleOutput)
    assert client.last_schema_repairs == 1


def test_complete_json_self_repairs_schema_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            content = json.dumps({"title": "Mouse"})  # missing price
            usage = {"prompt_tokens": 40, "completion_tokens": 10}
        else:
            content = json.dumps({"title": "Mouse", "price": 39.5})
            usage = {"prompt_tokens": 60, "completion_tokens": 12}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}], "usage": usage},
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(
        LLMConfig(provider="openai", model="gpt-4o-mini", api_key="test-key"),
        http_client=http,
    )
    result, p_tok, c_tok = client.complete_json("sys", "user", SampleOutput)
    assert result == SampleOutput(title="Mouse", price=39.5)
    assert attempts == 2
    assert client.last_schema_repairs == 1
    assert p_tok == 100
    assert c_tok == 22


def test_complete_json_self_repairs_invalid_json() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        content = (
            "not json at all" if attempts == 1 else json.dumps({"title": "Pad", "price": 19.0})
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(
        LLMConfig(provider="openai", model="gpt-4o-mini", api_key="test-key"),
        http_client=http,
    )
    result, _, _ = client.complete_json("sys", "user", SampleOutput)
    assert result == SampleOutput(title="Pad", price=19.0)
    assert attempts == 2
    assert client.last_schema_repairs == 1
