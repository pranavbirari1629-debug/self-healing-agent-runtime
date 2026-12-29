"""Provider-independent protocol for LLM services in the shar runtime."""

from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

from shar.llm.models import LLMMessage, LLMResponse
from shar.tools import ToolSpec


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol defining the provider-independent interface for an LLM service.

    Implementations translate shar's normalized message sequence and tool specifications
    into provider-specific payloads (e.g., Gemini REST, Anthropic, OpenAI), execute
    requests with strictly enforced timeouts and credentials, and parse results into LLMResponse.
    """

    @property
    def provider_name(self) -> str:
        """Machine-readable identifier for the provider backend (e.g. 'gemini', 'mock')."""
        ...

    @property
    def model_name(self) -> str:
        """Model identifier being targeted (e.g. 'gemini-3.8-flash', 'mock-model')."""
        ...

    def generate(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolSpec] = (),
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        """Generates an LLM response given conversation history, tools, and options.

        Args:
            messages: Chronological sequence of conversation turns.
            tools: Sequence of registered ToolSpec instances available for function calling.
            system_instruction: Optional top-level system prompt or persona guidelines.
            temperature: Sampling temperature (e.g. 0.0 for deterministic outputs).
            max_output_tokens: Optional limit on generated completion tokens.
            timeout_seconds: Strict wall-clock deadline in seconds for the provider call.

        Returns:
            An immutable, normalized LLMResponse.

        Raises:
            LLMTimeoutError: If the call exceeds timeout_seconds.
            LLMRateLimitError: If provider rate limits or quotas are exceeded.
            LLMAuthenticationError: If credentials or permissions are invalid.
            LLMProviderError: If the upstream provider returns an internal error.
            LLMResponseFormatError: If the response cannot be parsed into LLMResponse.
            LLMConfigurationError: If input parameters or configuration are invalid.
        """
        ...
