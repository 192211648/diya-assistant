"""Configuration settings for Diya AI Assistant."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single AI model."""
    name: str
    provider: str  # "ollama", "cloud"
    model_id: str
    size_mb: int
    context_length: int
    is_default: bool = False


@dataclass(frozen=True)
class VoiceConfig:
    """Voice recognition and TTS configuration."""
    enabled: bool = True
    stt_model: str = "vosk-model-small-en-us-0.15"
    tts_engine: str = "pyttsx3"
    wake_word: str = "hey diya"
    wake_word_enabled: bool = False
    push_to_talk: bool = True
    mute: bool = False
    sample_rate: int = 16000


@dataclass(frozen=True)
class GUIConfig:
    """GUI configuration."""
    theme: str = "dark"
    show_model_status: bool = True
    show_mic_status: bool = True
    animations_enabled: bool = True
    window_width: int = 600
    window_height: int = 500


@dataclass(frozen=True)
class Settings:
    """Global application settings."""
    preferred_provider: str = "ollama"
    fallback_provider: str = "cloud"
    ollama_host: str = "http://localhost:11434"
    cloud_api_key: str | None = None
    cloud_base_url: str = "https://api.openai.com/v1"

    models: tuple[ModelConfig, ...] = field(default_factory=lambda: (
        ModelConfig(
            name="TinyLlama 1.1B",
            provider="ollama",
            model_id="tinyllama:1.1b",
            size_mb=637,
            context_length=2048,
            is_default=True,
        ),
        ModelConfig(
            name="Qwen2 1.5B",
            provider="ollama",
            model_id="qwen2:1.5b",
            size_mb=934,
            context_length=4096,
            is_default=False,
        ),
        ModelConfig(
            name="Phi-3 Mini 3.8B",
            provider="ollama",
            model_id="phi3:mini",
            size_mb=2300,
            context_length=4096,
            is_default=False,
        ),
    ))

    voice: VoiceConfig = field(default_factory=VoiceConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)

    max_context_messages: int = 20
    system_prompt: str = "You are Diya, a helpful AI assistant. Keep responses concise and natural."

    data_dir: Path = field(default_factory=lambda: Path.home() / ".diya")
    models_dir: Path = field(default_factory=lambda: Path.home() / ".diya" / "models")
    logs_dir: Path = field(default_factory=lambda: Path.home() / ".diya" / "logs")

    def __post_init__(self) -> None:
        """Create necessary directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def default_model(self) -> ModelConfig:
        """Get the default model configuration."""
        for model in self.models:
            if model.is_default:
                return model
        return self.models[0] if self.models else ModelConfig(
            name="TinyLlama 1.1B",
            provider="ollama",
            model_id="tinyllama:1.1b",
            size_mb=637,
            context_length=2048,
        )


settings = Settings()
