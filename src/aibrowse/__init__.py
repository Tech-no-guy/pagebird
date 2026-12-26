"""aibrowse: Hybrid AI web automation and scraping built on Playwright."""

from aibrowse.browser import AIHelper, SmartBrowser, SmartPage
from aibrowse.cache import SelectorCache
from aibrowse.exceptions import (
    AIBrowseError,
    ConfigurationError,
    ElementNotFoundError,
    ExtractionError,
    LLMError,
)
from aibrowse.types import ActionPlan, ActionResult, DOMElement, LLMConfig, RunStats

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AIBrowseError",
    "AIHelper",
    "ActionPlan",
    "ActionResult",
    "ConfigurationError",
    "DOMElement",
    "ElementNotFoundError",
    "ExtractionError",
    "LLMConfig",
    "LLMError",
    "RunStats",
    "SelectorCache",
    "SmartBrowser",
    "SmartPage",
]
