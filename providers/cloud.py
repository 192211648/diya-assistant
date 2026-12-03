"""Cloud AI provider (OpenAI-compatible API)."""
from collections.abc import AsyncIterator

import httpx

from ..config.settings import settings
from .base import AIProvider, ModelInfo, ProviderStatus


class CloudProvider(AIProvider):
    """Cloud AI provider (OpenAI-compatible)."""

    @property
    def name(self) -> str:
        return "cloud"

    async def check_connection(self) -> ProviderStatus:
        """Check cloud API connectivity."""
        if not settings.cloud_api_key:
            return ProviderStatus(
                connected=False,
                message="No API key configured",
            )
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{settings.cloud_base_url}/models",
                    headers={"Authorization": f"Bearer {settings.cloud_api_key}"},
                )
                if response.status_code == 200:
                    data = response.json()
                    models = tuple(
                        ModelInfo(
                            id=model["id"],
                            name=model["id"],
                            size_mb=0,
                            context_length=4096,
                            is_available=True,
                        )
                        for model in data.get("data", [])
                    )
                    return ProviderStatus(
                        connected=True,
                        message=f"Connected to cloud API ({len(models)} models)",
                        models=models,
                    )
                return ProviderStatus(
                    connected=False,
                    message=f"Cloud API error: {response.status_code}",
                )
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as e:
            return ProviderStatus(connected=False, message=f"Error: {e}")

    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        stream: bool = True,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a response from cloud API (always yields chunks)."""
        if not settings.cloud_api_key:
            raise ValueError("No cloud API key configured")

        payload = {
            "model": model_id,
            "messages": messages,
            "stream": stream,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2048),
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            if stream:
                async with client.stream(
                    "POST",
                    f"{settings.cloud_base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {settings.cloud_api_key}"},
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            import json
                            data = json.loads(data_str)
                            delta = data.get("choices", [{}])[0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]
            else:
                response = await client.post(
                    f"{settings.cloud_base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {settings.cloud_api_key}"},
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if content:
                    yield content

    async def pull_model(self, model_id: str) -> AsyncIterator[str]:
        """Cloud models don't need pulling."""
        yield "Cloud models are available immediately"

    def is_model_available(self, model_id: str) -> bool:
        """Cloud models are always available if API key is set."""
        return bool(settings.cloud_api_key)
