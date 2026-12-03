"""Main Diya AI Assistant application."""
import asyncio
import sys
from typing import TYPE_CHECKING

import httpx

from .config.settings import settings
from .gui.main_window import AssistantState, create_window
from .models.conversation import ConversationManager
from .providers import AIProvider, registry
from .voice.voice_handler import MockVoiceHandler, VoiceHandler

if TYPE_CHECKING:
    from .gui.main_window import DiyaWindow


class DiyaApp:
    """Main Diya AI Assistant application."""

    def __init__(self, use_mock_voice: bool = False) -> None:
        self.provider: AIProvider | None = None
        self.conversation_manager = ConversationManager()
        self.voice = MockVoiceHandler() if use_mock_voice else VoiceHandler()
        self.window: DiyaWindow | None = None
        self._running = False
        self._setup_voice()

    def _setup_voice(self) -> None:
        """Setup voice callbacks."""
        self.voice.register_callback("on_text", self._on_voice_text)
        self.voice.register_callback("on_wake_word", self._on_wake_word)
        self.voice.register_callback("on_error", self._on_voice_error)
        self.voice.register_callback("on_listening_change", self._on_listening_change)

    def _on_voice_text(self, text: str) -> None:
        """Handle recognized voice text."""
        if self.window:
            self.window.after(0, lambda: self._send_message(text))

    def _on_wake_word(self, text: str) -> None:
        """Handle wake word detection."""
        if self.window:
            self.window.after(0, lambda: self.window._append_system(f"Wake word detected: {text}"))
            self.window.after(0, lambda: self.window.set_state(AssistantState.LISTENING))

    def _on_voice_error(self, error: str) -> None:
        """Handle voice error."""
        if self.window:
            self.window.after(0, lambda: self.window._append_error(error))

    def _on_listening_change(self, listening: bool) -> None:
        """Handle listening state change."""
        if self.window:
            state = AssistantState.LISTENING if listening else AssistantState.IDLE
            self.window.after(0, lambda: self.window.set_state(state))

    def _send_message(self, text: str) -> None:
        """Send message to AI."""
        if not self.provider:
            if self.window:
                self.window._append_error("No AI provider connected")
                self.window._set_generating(False)
            return

        self.conversation_manager.current.add_message("user", text)
        messages = self.conversation_manager.current.get_context_messages()

        if self.window:
            self.window._streaming_started = False
            self.window.set_state(AssistantState.THINKING)

        def generate() -> None:
            async def _gen() -> None:
                try:
                    async for chunk in self.provider.generate(
                        self.conversation_manager.current.model_id or settings.default_model.model_id,
                        messages,
                        stream=True,
                    ):
                        if not self._running:
                            break
                        if self.window:
                            self.window.after(0, lambda c=chunk: self.window.stream_response(c))

                    self.conversation_manager.current.add_message("assistant", "")

                except (httpx.RequestError, httpx.HTTPStatusError, ValueError, RuntimeError):
                    if self.window:
                        self.window.after(0, lambda: self.window._append_error("Generation error"))
                finally:
                    if self.window:
                        self.window.after(0, self.window.finish_stream)

            asyncio.run(_gen())

        import threading
        threading.Thread(target=generate, daemon=True).start()

    def _stop_generation(self) -> None:
        """Stop current generation."""
        self._running = False
        if self.window:
            self.window._set_generating(False)

    def _toggle_voice(self, enabled: bool) -> None:
        """Toggle voice input."""
        if enabled:
            self.voice.start_listening(push_to_talk=settings.voice.push_to_talk)
        else:
            self.voice.stop_listening()

    def _change_model(self, model_id: str) -> None:
        """Change the current model."""
        if self.conversation_manager.current:
            self.conversation_manager.current.model_id = model_id

    async def initialize(self) -> bool:
        """Initialize the application."""
        self.provider = await registry.auto_select()

        if self.provider:
            status = await self.provider.check_connection()
            if self.window:
                self.window.update_connection_status(status.connected, status.message)

            if not status.connected:
                return False

        model_id = settings.default_model.model_id if self.provider else None
        self.conversation_manager.new_conversation(model_id)

        return True

    def run(self) -> int:
        """Run the application."""
        self._running = True

        self.window = create_window(
            on_send=self._send_message,
            on_voice_toggle=self._toggle_voice,
            on_model_change=self._change_model,
            on_stop=self._stop_generation,
        )

        async def init_and_run() -> None:
            await self.initialize()
            if self.window:
                self.window.run()

        def start_gui() -> None:
            try:
                asyncio.run(init_and_run())
            except RuntimeError as e:
                print(f"Error: {e}")

        import threading
        gui_thread = threading.Thread(target=start_gui, daemon=True)
        gui_thread.start()
        gui_thread.join()

        return 0


def main() -> int:
    """Main entry point."""
    use_mock = "--mock-voice" in sys.argv

    app = DiyaApp(use_mock_voice=use_mock)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
