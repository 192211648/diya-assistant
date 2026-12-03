"""Ollama local AI provider."""
from collections.abc import AsyncIterator

import httpx

from ..config.settings import settings
from .base import AIProvider, ModelInfo, ProviderStatus


class OllamaProvider(AIProvider):
    """Ollama local AI provider implementation."""

    @property
    def name(self) -> str:
        return "ollama"

    async def check_connection(self) -> ProviderStatus:
        """Check Ollama connectivity and list available models."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{settings.ollama_host}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    models = tuple(
                        ModelInfo(
                            id=model["name"],
                            name=model["name"],
                            size_mb=model.get("size", 0) // (1024 * 1024),
                            context_length=4096,
                            is_available=True,
                        )
                        for model in data.get("models", [])
                    )
                    return ProviderStatus(
                        connected=True,
                        message=f"Connected to Ollama ({len(models)} models available)",
                        models=models,
                    )
                return ProviderStatus(
                    connected=False,
                    message=f"Ollama responded with status {response.status_code}",
                )
        except httpx.ConnectError:
            return ProviderStatus(
                connected=False,
                message="Cannot connect to Ollama. Is it running?",
            )
        except httpx.HTTPStatusError:
            return ProviderStatus(connected=False, message="HTTP error connecting to Ollama")
        except (ValueError, RuntimeError):
            return ProviderStatus(connected=False, message="Error connecting to Ollama")

    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        stream: bool = True,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a response from Ollama (always yields chunks)."""
        payload = {
            "model": model_id,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "top_p": kwargs.get("top_p", 0.9),
                "num_ctx": kwargs.get("num_ctx", 2048),
            },
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            if stream:
                async with client.stream(
                    "POST", f"{settings.ollama_host}/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            import json
                            data = json.loads(line)
                            if "message" in data and "content" in data["message"]:
                                yield data["message"]["content"]
                            if data.get("done", False):
                                break
            else:
                response = await client.post(
                    f"{settings.ollama_host}/api/chat", json=payload
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "")
                if content:
                    yield content

    async def pull_model(self, model_id: str) -> AsyncIterator[str]:
        """Pull/download a model from Ollama."""
        async with httpx.AsyncClient(timeout=300.0) as client, client.stream(
            "POST", f"{settings.ollama_host}/api/pull", json={"name": model_id}
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line:
                    import json
                    data = json.loads(line)
                    status = data.get("status", "")
                    if "completed" in data:
                        yield f"{status}: {data['completed']}/{data['total']}"
                    else:
                        yield status

    def is_model_available(self, model_id: str) -> bool:
        """Check if model exists locally (sync check)."""
        try:
            import httpx
            response = httpx.get(f"{settings.ollama_host}/api/tags", timeout=3.0)
            if response.status_code == 200:
                data = response.json()
                return any(m["name"] == model_id for m in data.get("models", []))
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError):
            # Network errors or JSON decode errors
            return False
        return False
