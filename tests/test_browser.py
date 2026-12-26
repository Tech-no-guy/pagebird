"""Tests for SmartPage hybrid selectors, caching, AI fallback, and extraction."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from aibrowse.browser import SmartPage
from aibrowse.cache import SelectorCache
from aibrowse.exceptions import ElementNotFoundError
from aibrowse.types import ActionPlan, RunStats


class Product(BaseModel):
    name: str
    price: float


class FakeLocator:
    def __init__(self, page: "FakePage", selector: str) -> None:
        self._page = page
        self._selector = selector

    @property
    def first(self) -> "FakeLocator":
        return self

    def count(self) -> int:
        return 1 if self._selector in self._page.existing_selectors else 0

    def click(self, timeout: int = 5000) -> None:
        if self._selector not in self._page.existing_selectors:
            raise TimeoutError(f"Selector not found: {self._selector}")
        self._page.events.append(("click", self._selector))

    def fill(self, value: str, timeout: int = 5000) -> None:
        if self._selector not in self._page.existing_selectors:
            raise TimeoutError(f"Selector not found: {self._selector}")
        self._page.events.append(("fill", self._selector, value))


class FakePage:
    def __init__(self, existing_selectors: set[str]) -> None:
        self.url = "https://shop.example.com/items"
        self.existing_selectors = existing_selectors
        self.events: list[tuple[Any, ...]] = []

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector)

    def evaluate(self, script: str, arg: Any) -> Any:
        if "querySelectorAll" in script and "maxElements" in script:
            return [
                {
                    "index": 0,
                    "tag": "button",
                    "role": "button",
                    "text": "Buy Now",
                    "placeholder": None,
                    "name": None,
                    "aria_label": None,
                    "href": None,
                    "input_type": None,
                    "selector": "#buy-new",
                }
            ]
        return "Keyboard $99.99"


class FakeLLM:
    def __init__(self, response: BaseModel) -> None:
        self.response = response
        self.calls = 0

    def complete_json(
        self, system_prompt: str, user_prompt: str, schema_model: type[BaseModel]
    ) -> tuple[BaseModel, int, int]:
        self.calls += 1
        return self.response, 80, 20


def test_hybrid_click_uses_selector_first_without_llm(tmp_path: Path) -> None:
    raw = FakePage({"#buy"})
    llm = FakeLLM(ActionPlan(found=True, index=0))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    result = page.click("#buy", fallback="buy button")
    assert result.source == "selector"
    assert llm.calls == 0
    assert page.stats().selector_hits == 1


def test_hybrid_click_heals_then_uses_cache(tmp_path: Path) -> None:
    raw = FakePage({"#buy-new"})
    llm = FakeLLM(ActionPlan(found=True, index=0, reason="matches Buy Now"))
    cache = SelectorCache(tmp_path / "c.json")
    page = SmartPage(raw, llm, cache, RunStats())  # type: ignore[arg-type]

    # First call: broken selector -> AI heals and caches '#buy-new'.
    first = page.click("#buy-old", fallback="buy now button")
    assert first.source == "ai"
    assert first.selector == "#buy-new"
    assert llm.calls == 1
    assert page.stats().healed_selectors == 1

    # Second call: broken selector -> served from cache with zero LLM calls!
    second = page.click("#buy-old", fallback="buy now button")
    assert second.source == "cache"
    assert second.selector == "#buy-new"
    assert llm.calls == 1
    assert page.stats().cache_hits == 1


def test_ai_locate_raises_when_not_found(tmp_path: Path) -> None:
    raw = FakePage(set())
    llm = FakeLLM(ActionPlan(found=False, reason="no match"))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    with pytest.raises(ElementNotFoundError):
        page.ai.act("delete account")


def test_ai_extract_returns_pydantic_model(tmp_path: Path) -> None:
    raw = FakePage(set())
    llm = FakeLLM(Product(name="Keyboard", price=99.99))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    product = page.ai.extract(Product, hint="product details")
    assert product == Product(name="Keyboard", price=99.99)
    stats = page.stats()
    assert stats.llm_calls == 1
    assert stats.total_tokens == 100
