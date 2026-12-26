# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-26

### Added
- `SmartBrowser` and `SmartPage` sync wrapper built on Playwright.
- Hybrid `click()` and `fill()` actions: deterministic CSS/XPath fast path with self-healing cache and AI fallback.
- `page.ai.locate()`, `page.ai.act()`, `page.ai.fill()`, and `page.ai.extract(schema)` for natural-language automation and Pydantic v2 structured extraction.
- Compact interactive DOM distiller and clean visible-text extractor to minimize token usage.
- Thread-safe local JSON `SelectorCache` with atomic writes.
- Provider-agnostic OpenAI-compatible `LLMClient` (OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Ollama, or custom `base_url`).
- `RunStats` observability tracking selector hits, cache hit rate, healed selectors, and token usage.
- Prompt-injection fencing in system prompts treating webpage content strictly as untrusted data.
- PEP 561 `py.typed` marker, unit tests, GitHub Actions CI, and PyPI Trusted Publishing workflow.
