class LLMError(Exception):
    """Base class for failures of a model call."""


class LLMRefusalError(LLMError):
    """The model declined to answer (a safety refusal)."""


class LLMIncompleteError(LLMError):
    """The call finished without a usable structured result (e.g. cut off)."""


class LLMUnavailableError(LLMError):
    """The provider could not be reached or returned an API error."""
