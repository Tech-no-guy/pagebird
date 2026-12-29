"""pagebird: Hybrid AI web automation and scraping built on Playwright."""

from pagebird.browser import AIHelper, SmartBrowser, SmartPage
from pagebird.cache import SelectorCache
from pagebird.exceptions import (
    ConfigurationError,
    ElementNotFoundError,
    ExtractionError,
    LLMError,
    PagebirdError,
)
from pagebird.types import (
    ActionPlan,
    ActionResult,
    AgentResult,
    AgentStep,
    AnswerResult,
    DOMElement,
    LLMConfig,
    RunStats,
)

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "AIHelper",
    "ActionPlan",
    "ActionResult",
    "AgentResult",
    "AgentStep",
    "AnswerResult",
    "ConfigurationError",
    "DOMElement",
    "ElementNotFoundError",
    "ExtractionError",
    "LLMConfig",
    "LLMError",
    "PagebirdError",
    "RunStats",
    "SelectorCache",
    "SmartBrowser",
    "SmartPage",
]
