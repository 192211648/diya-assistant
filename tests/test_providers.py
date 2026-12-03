"""Tests for AI providers."""
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from diya_assistant.providers.base import ModelInfo, ProviderStatus
from diya_assistant.providers.cloud import CloudProvider
from diya_assistant.providers.ollama import OllamaProvider


class TestProviderStatus:
    """Tests for ProviderStatus dataclass."""

    def test_connected_status(self):
        status = ProviderStatus(connected=True, message="OK")
        assert status.connected is True
        assert status.message == "OK"

    def test_disconnected_status(self):
        status = ProviderStatus(connected=False, message="Error")
        assert status.connected is False
        assert status.message == "Error"


class TestModelInfo:
    """Tests for ModelInfo dataclass."""

    def test_model_info_creation(self):
        model = ModelInfo(
            id="test-model",
            name="Test Model",
            size_mb=100,
            context_length=2048,
            is_available=True,
        )
        assert model.id == "test-model"
        assert model.name == "Test Model"
        assert model.size_mb == 100
        assert model.context_length == 2048
        assert model.is_available is True


class TestOllamaProvider:
    """Tests for Ollama provider."""

    @pytest.fixture
    def provider(self):
        return OllamaProvider()

    @pytest.mark.asyncio
    async def test_check_connection_success(self, provider):
        """Test successful connection check."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "tinyllama:1.1b", "size": 637 * 1024 * 1024},
                {"name": "qwen2:1.5b", "size": 934 * 1024 * 1024},
            ]
        }

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_response)
            status = await provider.check_connection()

        assert status.connected is True
        assert len(status.models) == 2
        assert status.models[0].id == "tinyllama:1.1b"

    @pytest.mark.asyncio
    async def test_check_connection_failure(self, provider):
        """Test connection failure."""
        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.get = AsyncMock(
                side_effect=httpx.ConnectError("Connection refused")
            )
            status = await provider.check_connection()

        assert status.connected is False
        assert "Error" in status.message or "Cannot connect" in status.message

    @pytest.mark.asyncio
    async def test_generate_non_stream(self, provider):
        """Test non-streaming generation."""
        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = MagicMock(return_value={
            "message": {"content": "Hello world"}
        })

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch("httpx.AsyncClient", return_value=mock_client):
            chunks = []
            async for chunk in provider.generate("test-model", [{"role": "user", "content": "Hi"}], stream=False):
                chunks.append(chunk)

        assert chunks == ["Hello world"]

    def test_is_model_available(self, provider):
        """Test model availability check."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [{"name": "tinyllama:1.1b"}]}

        with patch("httpx.get") as mock_get:
            mock_get.return_value = mock_response
            available = provider.is_model_available("tinyllama:1.1b")

        assert available is True


class TestCloudProvider:
    """Tests for Cloud provider."""

    @pytest.fixture
    def provider(self):
        return CloudProvider()

    @pytest.mark.asyncio
    async def test_check_connection_no_api_key(self, provider):
        """Test connection without API key."""
        with patch("diya_assistant.config.settings.settings") as mock_settings:
            mock_settings.cloud_api_key = None
            status = await provider.check_connection()
            assert status.connected is False
            assert "No API key" in status.message

    def test_is_model_available_no_key(self, provider):
        """Test model availability without API key."""
        with patch("diya_assistant.config.settings.settings") as mock_settings:
            mock_settings.cloud_api_key = None
            assert provider.is_model_available("gpt-3.5-turbo") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
