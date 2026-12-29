"""Provider-agnostic OpenAI-compatible LLM client built on httpx."""

from __future__ import annotations

import json
import re
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from pagebird.exceptions import ConfigurationError, ExtractionError, LLMError
from pagebird.types import LLMConfig

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def strip_json_fences(raw: str) -> str:
    """Remove surrounding Markdown code fences if a model wraps JSON output."""
    text = raw.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    return text


def parse_json_payload(raw: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text with clear error reporting."""
    cleaned = strip_json_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # Fallback: try extracting the first JSON object block.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError as inner:
                raise LLMError(f"Model did not return valid JSON: {inner}") from inner
        else:
            raise LLMError(f"Model did not return valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMError(f"Expected a JSON object from model, got {type(parsed).__name__}.")
    return parsed


class LLMClient:
    """Lightweight chat-completions client supporting any OpenAI-compatible API."""

    def __init__(self, config: LLMConfig, http_client: httpx.Client | None = None) -> None:
        self.config = config
        try:
            self.base_url = config.resolved_base_url()
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

        self.api_key = config.resolved_api_key()
        is_local = self.base_url.startswith("http://localhost") or self.base_url.startswith(
            "http://127.0.0.1"
        )
        if not self.api_key and not is_local:
            raise ConfigurationError(
                f"An api_key is required for provider {config.provider!r} ({self.base_url}). "
                "Pass api_key explicitly or set the provider's environment variable."
            )

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout)
        self.last_retries = 0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _post_with_retry(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> httpx.Response:
        max_attempts = max(1, self.config.max_retries + 1)
        self.last_retries = 0
        last_error: Exception | None = None

        for attempt in range(max_attempts):
            try:
                response = self._client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt + 1 < max_attempts:
                    self.last_retries += 1
                    time.sleep(self.config.retry_backoff * (2**attempt))
                    continue
                raise LLMError(f"LLM request failed ({url}): {exc}") from exc

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < max_attempts:
                self.last_retries += 1
                time.sleep(self.config.retry_backoff * (2**attempt))
                continue

            return response

        raise LLMError(f"LLM request failed ({url}): {last_error}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
    ) -> tuple[T, int, int]:
        """Call the LLM and validate its JSON response against a Pydantic model.

        Returns a tuple of (validated_model, prompt_tokens, completion_tokens).
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }

        url = f"{self.base_url}/chat/completions"
        response = self._post_with_retry(url, headers, payload)

        if response.status_code >= 400:
            raise LLMError(f"LLM API returned HTTP {response.status_code}: {response.text[:300]}")

        body = response.json()
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {body!r}") from exc

        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        data = parse_json_payload(content)
        try:
            validated = schema_model.model_validate(data)
        except ValidationError as exc:
            raise ExtractionError(
                f"LLM output failed {schema_model.__name__} validation: {exc}"
            ) from exc

        return validated, prompt_tokens, completion_tokens
