# Diya AI Assistant

A local AI assistant with Ollama and cloud provider support.

## Features

- **Local AI**: Connects to Ollama for offline AI capabilities
- **Cloud fallback**: Support for OpenAI-compatible APIs
- **Voice input**: Optional speech-to-text with Vosk (offline)
- **Text-to-speech**: Optional TTS with pyttsx3 (offline)
- **Conversation memory**: Persistent conversation history
- **Jarvis-style UI**: Dark theme with animated status indicators

## Hardware Requirements

- **CPU**: 2 cores minimum (Intel i3 or equivalent)
- **RAM**: 8GB recommended
- **Storage**: 1-4GB for models (depending on model size)

## Recommended Models for Your Hardware

Based on your Intel i3-7130U (2 cores, 8GB RAM):

1. **TinyLlama 1.1B** (~637MB) - Recommended default
2. **Qwen2 1.5B** (~934MB) - Better quality, slightly larger
3. **Phi-3 Mini 3.8B** (~2.3GB) - Good balance of quality and size

## Installation

```bash
pip install -e .
```

## Usage

```bash
# Start with mock voice (for systems without audio)
diya --mock-voice

# Or run directly
python -m diya_assistant.app
```

## Setup Ollama

Install Ollama from https://ollama.com:

```bash
# Pull a model
ollama pull tinyllama:1.1b

# Or pull a larger model
ollama pull qwen2:1.5b
```

## Voice Setup (Optional)

```bash
pip install -e ".[voice]"

# Download Vosk model
# https://alphacephei.com/vosk/models
```

## Development

```bash
# Run tests
python -m pytest tests/ -v

# Lint
ruff check .
ruff format .
```

## Configuration

Edit `diya_assistant/config/settings.py` to customize:
- Default model preferences
- Provider settings (Ollama host, cloud API key)
- Voice settings (wake word, push-to-talk)
- Window dimensions and theme