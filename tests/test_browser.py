"""Tests for SmartPage hybrid selectors, caching, AI actions, Q&A, and agent loop."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from pagebird.browser import SmartPage
from pagebird.cache import SelectorCache
from pagebird.exceptions import ElementNotFoundError
from pagebird.types import ActionPlan, AgentStep, AnswerResult, RunStats


class Product(BaseModel):
    name: str
    price: float


class FakeKeyboard:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self._events = events

    def press(self, key: str) -> None:
        self._events.append(("press", key))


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
        if (
            self._selector not in self._page.existing_selectors
            or self._selector in self._page.unclickable_selectors
        ):
            raise TimeoutError(f"Cannot click selector: {self._selector}")
        self._page.events.append(("click", self._selector))

    def fill(self, value: str, timeout: int = 5000) -> None:
        if self._selector not in self._page.existing_selectors:
            raise TimeoutError(f"Selector not found: {self._selector}")
        self._page.events.append(("fill", self._selector, value))


class FakePage:
    def __init__(
        self,
        existing_selectors: set[str],
        unclickable_selectors: set[str] | None = None,
    ) -> None:
        self.url = "https://shop.example.com/items"
        self.existing_selectors = existing_selectors
        self.unclickable_selectors = unclickable_selectors or set()
        self.events: list[tuple[Any, ...]] = []
        self.keyboard = FakeKeyboard(self.events)
        self.last_text_args: Any = None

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
                    "value": None,
                    "checked": None,
                    "disabled": False,
                    "selector": "#buy-new",
                },
                {
                    "index": 1,
                    "tag": "input",
                    "role": "textbox",
                    "text": "",
                    "placeholder": "Search",
                    "name": "q",
                    "aria_label": None,
                    "href": None,
                    "input_type": "search",
                    "value": None,
                    "checked": None,
                    "disabled": False,
                    "selector": 'input[name="q"]',
                },
            ]
        self.last_text_args = arg
        return "Keyboard $99.99"


class FakeLLM:
    def __init__(self, responses: BaseModel | list[BaseModel]) -> None:
        self._responses = responses if isinstance(responses, list) else [responses]
        self.calls = 0
        self.last_retries = 0

    def complete_json(
        self, system_prompt: str, user_prompt: str, schema_model: type[BaseModel]
    ) -> tuple[BaseModel, int, int]:
        resp = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return resp, 80, 20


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

    first = page.click("#buy-old", fallback="buy now button")
    assert first.source == "ai"
    assert first.selector == "#buy-new"
    assert llm.calls == 1
    assert page.stats().healed_selectors == 1

    second = page.click("#buy-old", fallback="buy now button")
    assert second.source == "cache"
    assert second.selector == "#buy-new"
    assert llm.calls == 1
    assert page.stats().cache_hits == 1


def test_stale_cached_selector_evicted_and_rehealed(tmp_path: Path) -> None:
    raw = FakePage(existing_selectors={"#stale", "#buy-new"}, unclickable_selectors={"#stale"})
    cache = SelectorCache(tmp_path / "c.json")
    cache.set("shop.example.com", "click", "buy now button", "#stale")
    llm = FakeLLM(ActionPlan(found=True, index=0, reason="re-healed"))
    page = SmartPage(raw, llm, cache, RunStats())  # type: ignore[arg-type]

    result = page.click("#missing", fallback="buy now button")
    assert result.source == "ai"
    assert result.selector == "#buy-new"
    assert page.stats().stale_cache_evictions == 1
    assert cache.get("shop.example.com", "click", "buy now button") == "#buy-new"


def test_ai_locate_raises_when_not_found(tmp_path: Path) -> None:
    raw = FakePage(set())
    llm = FakeLLM(ActionPlan(found=False, reason="no match"))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    with pytest.raises(ElementNotFoundError):
        page.ai.act("delete account")


def test_ai_extract_supports_scoped_selector(tmp_path: Path) -> None:
    raw = FakePage(set())
    llm = FakeLLM(Product(name="Keyboard", price=99.99))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    product = page.ai.extract(Product, hint="product details", selector="#product-card")
    assert product == Product(name="Keyboard", price=99.99)
    assert raw.last_text_args == {"maxChars": 12000, "selector": "#product-card"}
    stats = page.stats()
    assert stats.llm_calls == 1
    assert stats.total_tokens == 100


def test_ai_ask_returns_grounded_answer(tmp_path: Path) -> None:
    raw = FakePage(set())
    llm = FakeLLM(AnswerResult(answer="$99.99", found=True, evidence="Keyboard $99.99"))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    ans = page.ai.ask("How much is the keyboard?", selector="#product-card")
    assert ans.found is True
    assert ans.answer == "$99.99"
    assert raw.last_text_args == {"maxChars": 12000, "selector": "#product-card"}


def test_ai_run_executes_multistep_goal(tmp_path: Path) -> None:
    raw = FakePage({'input[name="q"]', "#buy-new"})
    llm = FakeLLM(
        [
            AgentStep(action="fill", index=1, value="keyboard", reason="type query"),
            AgentStep(action="press", value="Enter", reason="submit search"),
            AgentStep(action="click", index=0, reason="open result"),
            AgentStep(action="done", reason="opened product"),
        ]
    )
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    res = page.ai.run("search for keyboard and buy it", max_steps=6)
    assert res.success is True
    assert res.steps_taken == 4
    assert ("fill", 'input[name="q"]', "keyboard") in raw.events
    assert ("press", "Enter") in raw.events
    assert ("click", "#buy-new") in raw.events
    assert page.stats().llm_calls == 4


def test_ai_run_aborts_on_repeated_stuck_action(tmp_path: Path) -> None:
    raw = FakePage({"#buy-new"})
    llm = FakeLLM(AgentStep(action="click", index=0, reason="keep clicking"))
    page = SmartPage(raw, llm, SelectorCache(tmp_path / "c.json"), RunStats())  # type: ignore[arg-type]

    res = page.ai.run("reach checkout", max_steps=8)
    assert res.success is False
    assert res.steps_taken == 3
    assert "repeated the same action" in res.summary
    assert llm.calls == 3
