"""Provider-independent LLM contracts and data models for shar."""

from shar.llm.models import (
    FunctionCall,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMFinishReason,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    LLMUsage,
    sanitize_credentials,
)
from shar.llm.provider import LLMProvider
from shar.llm.planner import DEFAULT_SYSTEM_INSTRUCTION, LLMPlanner
from shar.llm.gemini import DEFAULT_GEMINI_MODEL, GeminiProvider

__all__ = [
    # Enums
    "LLMRole",
    "LLMFinishReason",
    # Models
    "FunctionCall",
    "LLMUsage",
    "LLMResponse",
    "LLMMessage",
    # Protocol & Planner & Providers
    "LLMProvider",
    "LLMPlanner",
    "GeminiProvider",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_SYSTEM_INSTRUCTION",
    # Exceptions
    "LLMError",
    "LLMProviderError",
    "LLMTimeoutError",
    "LLMRateLimitError",
    "LLMAuthenticationError",
    "LLMConfigurationError",
    "LLMResponseFormatError",
    # Utilities
    "sanitize_credentials",
]
