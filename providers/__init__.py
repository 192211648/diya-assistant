"""AI Provider factory and registry."""
from ..config.settings import settings
from .base import AIProvider, ProviderStatus
from .cloud import CloudProvider
from .ollama import OllamaProvider


class ProviderRegistry:
    """Registry for managing AI providers."""

    def __init__(self) -> None:
        self._providers: dict[str, AIProvider] = {}
        self._current_provider: AIProvider | None = None
        self._register_default_providers()

    def _register_default_providers(self) -> None:
        """Register built-in providers."""
        self.register(OllamaProvider())
        self.register(CloudProvider())

    def register(self, provider: AIProvider) -> None:
        """Register a provider."""
        self._providers[provider.name] = provider

    def get(self, name: str) -> AIProvider | None:
        """Get a provider by name."""
        return self._providers.get(name)

    @property
    def current(self) -> AIProvider | None:
        """Get the currently active provider."""
        return self._current_provider

    @current.setter
    def current(self, provider: AIProvider) -> None:
        self._current_provider = provider

    async def check_all(self) -> dict[str, ProviderStatus]:
        """Check all registered providers."""
        results = {}
        for name, provider in self._providers.items():
            results[name] = await provider.check_connection()
        return results

    async def auto_select(self) -> AIProvider:
        """Automatically select the best available provider."""
        # Try preferred provider first
        preferred = self.get(settings.preferred_provider)
        if preferred:
            status = await preferred.check_connection()
            if status.connected:
                self._current_provider = preferred
                return preferred

        # Try fallback
        fallback = self.get(settings.fallback_provider)
        if fallback:
            status = await fallback.check_connection()
            if status.connected:
                self._current_provider = fallback
                return fallback

        # Return first connected
        for provider in self._providers.values():
            status = await provider.check_connection()
            if status.connected:
                self._current_provider = provider
                return provider

        # Return preferred anyway (will show error on use)
        self._current_provider = preferred or next(iter(self._providers.values()))
        return self._current_provider


# Global registry
registry = ProviderRegistry()
