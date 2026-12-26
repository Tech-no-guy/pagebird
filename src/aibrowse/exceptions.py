"""Exception hierarchy for aibrowse."""


class AIBrowseError(Exception):
    """Base exception for all aibrowse errors."""


class ConfigurationError(AIBrowseError):
    """Raised when provider, model, or API key configuration is invalid."""


class LLMError(AIBrowseError):
    """Raised when the configured LLM provider returns an error or invalid output."""


class ElementNotFoundError(AIBrowseError):
    """Raised when neither deterministic selectors nor AI fallback locate an element."""


class ExtractionError(AIBrowseError):
    """Raised when structured extraction fails schema validation."""
