# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.3] - 2026-12-31

### Changed
- Replaced local `Development` setup commands in `README.md` with a concise link to `CONTRIBUTING.md` for a cleaner PyPI page.

## [0.2.2] - 2026-12-31

### Improved
- **JSON & schema self-repair retry:** `LLMClient.complete_json()` now performs up to one repair turn when a model returns invalid JSON or output that fails Pydantic validation, feeding the exact error back to the model and accumulating token usage.
- **Agent stuck-loop guard:** `page.ai.run()` now detects repeated identical actions on the same URL and aborts early instead of burning remaining `max_steps`.
- Added `schema_repairs` counter to `RunStats`.

## [0.2.1] - 2026-12-29

### Changed
- Polished `README.md` for PyPI (removed internal Pending Publisher setup instructions and added PyPI, Python, license, and CI badges).

## [0.2.0] - 2026-12-29

### Added
- `page.ai.ask(question, selector=None)` for grounded natural-language Q&A over page content (`AnswerResult`).
- `page.ai.run(goal, max_steps=8)` bounded multi-step autonomous agent loop (`AgentStep`, `AgentResult`) supporting `click`, `fill`, `press`, `done`, and `fail`.
- `page.wait_for(selector, timeout_ms=None)` helper on `SmartPage`.
- Scoped text extraction via `selector` parameter on `extract_visible_text()`, `page.ai.extract()`, and `page.ai.ask()`.
- Automatic environment variable API key discovery (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`) when `api_key` is omitted.
- Automatic retry with exponential backoff on transient LLM HTTP errors (`429`, `500`, `502`, `503`, `504`) and network failures (`max_retries=2`, `retry_backoff=0.5`).
- `retries` and `stale_cache_evictions` counters on `RunStats`.

### Improved
- Richer DOM snapshot metadata: `DOMElement` now captures `value` (excluding password inputs), `checked`, and `disabled` states.
- Self-healing cache eviction: if a cached selector still exists in the DOM but fails interaction (e.g., hidden or intercepted), `SmartPage` now evicts the stale entry and re-heals via AI automatically.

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
