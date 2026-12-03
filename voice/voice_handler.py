"""Voice recognition and TTS handling."""
import importlib.util
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from ..config.settings import settings


@dataclass
class VoiceResult:
    """Result from voice recognition."""
    text: str
    confidence: float
    success: bool
    error: str | None = None


class VoiceHandler:
    """Handles speech recognition and text-to-speech."""

    def __init__(self) -> None:
        self._enabled = settings.voice.enabled
        self._muted = settings.voice.mute
        self._wake_word_enabled = settings.voice.wake_word_enabled
        self._wake_word = settings.voice.wake_word.lower()
        self._push_to_talk = settings.voice.push_to_talk
        self._listening = False
        self._audio_queue: queue.Queue = queue.Queue()
        self._callbacks: dict[str, list[Callable]] = {
            "on_text": [],
            "on_wake_word": [],
            "on_error": [],
            "on_listening_change": [],
        }
        self._init_engines()

    def _init_engines(self) -> None:
        """Initialize STT and TTS engines."""
        self._vosk_available = importlib.util.find_spec("vosk") is not None
        self._tts_available = importlib.util.find_spec("pyttsx3") is not None

    def register_callback(self, event: str, callback: Callable) -> None:
        """Register a callback for voice events."""
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _emit(self, event: str, *args, **kwargs) -> None:
        """Emit event to all registered callbacks."""
        for callback in self._callbacks.get(event, []):
            try:
                callback(*args, **kwargs)
            except (TypeError, ValueError, AttributeError):
                # Expected callback errors - log in production
                pass

    def start_listening(self, push_to_talk: bool = False) -> bool:
        """Start voice recognition."""
        if not self._enabled or self._listening:
            return False

        if not self._vosk_available:
            self._emit("on_error", "Vosk not installed. Run: pip install vosk")
            return False

        self._listening = True
        self._push_to_talk = push_to_talk
        self._emit("on_listening_change", True)

        threading.Thread(target=self._listen_loop, daemon=True).start()
        return True

    def stop_listening(self) -> None:
        """Stop voice recognition."""
        self._listening = False
        self._emit("on_listening_change", False)

    def _listen_loop(self) -> None:
        """Background listening loop."""
        try:
            import json

            import pyaudio
            import vosk

            model_path = self._get_vosk_model_path()
            if not model_path:
                self._emit("on_error", "Vosk model not found")
                self._listening = False
                self._emit("on_listening_change", False)
                return

            model = vosk.Model(model_path)
            rec = vosk.KaldiRecognizer(model, settings.voice.sample_rate)

            p = pyaudio.PyAudio()
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=settings.voice.sample_rate,
                input=True,
                frames_per_buffer=8192,
            )
            stream.start_stream()

            while self._listening:
                try:
                    data = stream.read(4096, exception_on_overflow=False)
                    if rec.AcceptWaveform(data):
                        result = json.loads(rec.Result())
                        text = result.get("text", "").strip()
                        if text:
                            self._process_text(text)
                    else:
                        partial = json.loads(rec.PartialResult())
                        partial_text = partial.get("partial", "").strip()
                        if partial_text and self._wake_word_enabled:
                            self._check_wake_word(partial_text)
                except (OSError, ValueError, json.JSONDecodeError):
                    if self._listening:
                        time.sleep(0.1)

            stream.stop_stream()
            stream.close()
            p.terminate()

        except (OSError, ImportError, RuntimeError) as e:
            self._emit("on_error", f"Voice error: {e}")
            self._listening = False
            self._emit("on_listening_change", False)

    def _get_vosk_model_path(self) -> str | None:
        """Get path to Vosk model."""
        from pathlib import Path

        model_dir = settings.models_dir / "vosk" / settings.voice.stt_model
        if model_dir.exists():
            return str(model_dir)

        for base in [Path.home() / ".vosk", Path("/usr/share/vosk"), Path("C:/vosk")]:
            path = base / settings.voice.stt_model
            if path.exists():
                return str(path)
        return None

    def _check_wake_word(self, text: str) -> None:
        """Check if wake word detected in partial result."""
        if self._wake_word in text.lower():
            self._emit("on_wake_word", text)

    def _process_text(self, text: str) -> None:
        """Process recognized text."""
        if self._wake_word_enabled and self._wake_word not in text.lower():
            return

        self._emit("on_text", text)

    def speak(self, text: str) -> bool:
        """Speak text using TTS."""
        if self._muted or not self._tts_available:
            return False

        def _speak():
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty('rate', 180)
                engine.setProperty('volume', 0.9)
                engine.say(text)
                engine.runAndWait()
            except (ImportError, RuntimeError, OSError) as e:
                self._emit("on_error", f"TTS error: {e}")

        threading.Thread(target=_speak, daemon=True).start()
        return True

    def set_muted(self, muted: bool) -> None:
        """Set mute state."""
        self._muted = muted

    def set_enabled(self, enabled: bool) -> None:
        """Enable/disable voice."""
        self._enabled = enabled
        if not enabled:
            self.stop_listening()

    def set_wake_word_enabled(self, enabled: bool) -> None:
        """Enable/disable wake word detection."""
        self._wake_word_enabled = enabled

    @property
    def is_listening(self) -> bool:
        return self._listening

    @property
    def is_muted(self) -> bool:
        return self._muted


class MockVoiceHandler(VoiceHandler):
    """Mock voice handler for testing without audio hardware."""

    def __init__(self) -> None:
        super().__init__()
        self._vosk_available = True
        self._tts_available = True

    def start_listening(self, push_to_talk: bool = False) -> bool:
        self._listening = True
        self._emit("on_listening_change", True)
        return True

    def stop_listening(self) -> None:
        self._listening = False
        self._emit("on_listening_change", False)

    def speak(self, text: str) -> bool:
        self._emit("on_text", f"[TTS] {text}")
        return True
