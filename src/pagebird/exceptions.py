"""Exception hierarchy for pagebird."""


class PagebirdError(Exception):
    """Base exception for all pagebird errors."""


class ConfigurationError(PagebirdError):
    """Raised when provider, model, or API key configuration is invalid."""


class LLMError(PagebirdError):
    """Raised when the configured LLM provider returns an error or invalid output."""


class ElementNotFoundError(PagebirdError):
    """Raised when neither deterministic selectors nor AI fallback locate an element."""


class ExtractionError(PagebirdError):
    """Raised when structured extraction fails schema validation."""
