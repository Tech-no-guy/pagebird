# pagebird

[![PyPI](https://img.shields.io/pypi/v/pagebird)](https://pypi.org/project/pagebird/)
[![Python](https://img.shields.io/pypi/pyversions/pagebird)](https://pypi.org/project/pagebird/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Tech-no-guy/pagebird/blob/main/LICENSE)
[![CI](https://github.com/Tech-no-guy/pagebird/actions/workflows/ci.yml/badge.svg)](https://github.com/Tech-no-guy/pagebird/actions/workflows/ci.yml)

**Hybrid AI web automation and scraping built on Playwright.**

Write familiar, fast, Selenium/Playwright-style Python scripts—backed by **self-healing CSS selectors**, a **local selector cache**, **compressed DOM context**, and **Pydantic structured extraction** using your own LLM API key.

## Why `pagebird`?

- **Zero-token fast path + AI fallback:** Normal CSS/XPath selectors run first (`0` tokens). When a site redesign breaks a selector, the LLM finds the new element from a compact interactive DOM snapshot and **caches the healed selector** locally so the next run is free again.
- **Provider-agnostic (BYOK):** One lightweight `httpx` client works with OpenAI, Gemini, Groq, DeepSeek, OpenRouter, or local Ollama—no heavy agent framework dependencies.
- **Typed structured extraction:** Extract messy pages directly into validated **Pydantic v2** models.
- **Prompt-injection aware:** Webpage content is strictly fenced and treated as untrusted data, never instructions.
- **Built-in observability:** Track selector hits, cache hit rate, healed selectors, and token usage with `page.stats()`.

## Installation

```bash
pip install pagebird
playwright install chromium
```

## Quick Start

```python
from pydantic import BaseModel
from pagebird import SmartBrowser


class Product(BaseModel):
    name: str
    price: float
    in_stock: bool


class Catalog(BaseModel):
    products: list[Product]


with SmartBrowser(
    provider="gemini",  # openai | gemini | groq | openrouter | deepseek | ollama
    model="gemini-2.5-flash",
    api_key="YOUR_API_KEY",
) as page:
    page.goto("https://example.com/shop")

    # Hybrid: tries '#old-search-btn' first, heals via cache or AI if broken.
    page.click("#old-search-btn", fallback="the search submit button")

    # Pure natural-language actions:
    page.ai.act("dismiss the cookie banner if visible")
    page.ai.fill("search input box", "mechanical keyboard")
    page.ai.act("submit the search")

    # Structured Pydantic extraction (optionally scoped with `selector=` to save tokens):
    catalog = page.ai.extract(Catalog, hint="all product cards", selector="#results")
    print(catalog.products)

    # Grounded Q&A over the current page:
    ans = page.ai.ask("Is free shipping available?")
    print(ans.answer, ans.evidence)

    # Autonomous multi-step goal loop:
    result = page.ai.run("filter by in-stock items and open the first result", max_steps=6)
    print(result.success, result.summary)

    print(page.stats())
```

### Environment Variable API Keys

If you omit `api_key`, `pagebird` automatically checks standard provider environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`):

```python
# Reads GEMINI_API_KEY from environment and retries transient 429/5xx errors automatically
with SmartBrowser(provider="gemini", model="gemini-2.5-flash") as page:
    page.goto("https://example.com")
    page.ai.ask("What is this site about?")
```

### Using Local Ollama (no API key needed)

```python
with SmartBrowser(provider="ollama", model="llama3.2") as page:
    page.goto("https://example.com")
    page.ai.act("click the More information link")
```

### Using Any Custom OpenAI-Compatible Endpoint

```python
with SmartBrowser(
    base_url="https://your-gateway.example.com/v1",
    model="your-model-name",
    api_key="YOUR_API_KEY",
) as page:
    ...
```

## Supported Providers

| Provider | Default `base_url` |
| :--- | :--- |
| `openai` | `https://api.openai.com/v1` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `groq` | `https://api.groq.com/openai/v1` |
| `openrouter` | `https://openrouter.ai/api/v1` |
| `deepseek` | `https://api.deepseek.com/v1` |
| `ollama` | `http://localhost:11434/v1` |

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](https://github.com/Tech-no-guy/pagebird/blob/main/CONTRIBUTING.md) for local setup and testing.

## License

MIT — see [LICENSE](https://github.com/Tech-no-guy/pagebird/blob/main/LICENSE).
