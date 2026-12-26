"""Core data models for pagebird."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

PROVIDER_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "ollama": "http://localhost:11434/v1",
}


class LLMConfig(BaseModel):
    """Provider-agnostic configuration for any OpenAI-compatible LLM endpoint."""

    model: str
    api_key: str | None = None
    provider: str = "openai"
    base_url: str | None = None
    temperature: float = 0.0
    timeout: float = 60.0
    max_tokens: int = 2048

    def resolved_base_url(self) -> str:
        """Return the normalized base URL without a trailing slash."""
        if self.base_url:
            return self.base_url.rstrip("/")
        key = self.provider.lower().strip()
        if key not in PROVIDER_BASE_URLS:
            supported = ", ".join(sorted(PROVIDER_BASE_URLS))
            raise ValueError(
                f"Unknown provider {self.provider!r}. Pass base_url explicitly or choose "
                f"from: {supported}."
            )
        return PROVIDER_BASE_URLS[key]


class DOMElement(BaseModel):
    """Compact representation of a single interactive DOM element."""

    index: int
    tag: str
    role: str | None = None
    text: str = ""
    placeholder: str | None = None
    name: str | None = None
    aria_label: str | None = None
    href: str | None = None
    input_type: str | None = None
    selector: str

    def to_compact_line(self) -> str:
        """Format element into a token-efficient single line for LLM prompts."""
        parts = [f"[{self.index}]", self.tag]
        if self.input_type:
            parts.append(f"type={self.input_type!r}")
        if self.role:
            parts.append(f"role={self.role!r}")
        if self.aria_label:
            parts.append(f"aria={self.aria_label!r}")
        if self.placeholder:
            parts.append(f"placeholder={self.placeholder!r}")
        if self.name:
            parts.append(f"name={self.name!r}")
        if self.text:
            snippet = self.text.replace("\n", " ").strip()[:80]
            parts.append(f'"{snippet}"')
        if self.href:
            parts.append(f"href={self.href[:60]!r}")
        return " ".join(parts)


class ActionPlan(BaseModel):
    """Structured decision returned by the LLM when locating an element."""

    found: bool
    index: int | None = None
    selector: str | None = None
    reason: str = ""


class ActionResult(BaseModel):
    """Outcome of a single hybrid or AI browser action."""

    action: Literal["click", "fill", "press", "hover"]
    source: Literal["selector", "cache", "ai"]
    selector: str
    target: str


class RunStats(BaseModel):
    """Observability counters for token usage, caching, and self-healing."""

    selector_hits: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    healed_selectors: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return (self.cache_hits / total) if total else 0.0

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
