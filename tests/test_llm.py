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


def test_llm_client_requires_api_key_for_remote_provider() -> None:
    with pytest.raises(ConfigurationError):
        LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))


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
