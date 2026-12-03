"""Base AI provider interface."""
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    """Information about an available model."""
    id: str
    name: str
    size_mb: int
    context_length: int
    is_available: bool = True


@dataclass(frozen=True)
class ProviderStatus:
    """Provider connection status."""
    connected: bool
    message: str
    models: tuple[ModelInfo, ...] = ()


class AIProvider(ABC):
    """Abstract base class for AI providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier."""

    @abstractmethod
    async def check_connection(self) -> ProviderStatus:
        """Check provider connectivity and list available models."""

    @abstractmethod
    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        stream: bool = True,
        **kwargs,
    ) -> AsyncIterator[str] | str:
        """Generate a response from the model."""

    @abstractmethod
    async def pull_model(self, model_id: str) -> AsyncIterator[str]:
        """Download/pull a model."""

    @abstractmethod
    def is_model_available(self, model_id: str) -> bool:
        """Check if a model is available locally."""
