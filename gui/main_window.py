"""Main GUI window for Diya AI Assistant."""
import asyncio
import threading
from collections.abc import Callable
from enum import Enum

import customtkinter as ctk

from ..config.settings import settings


class AssistantState(Enum):
    """Assistant visual states."""
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


class DiyaWindow(ctk.CTk):
    """Main application window with Jarvis-style interface."""

    def __init__(
        self,
        on_send: Callable[[str], None],
        on_voice_toggle: Callable[[bool], None],
        on_model_change: Callable[[str], None],
        on_stop: Callable[[], None],
    ) -> None:
        super().__init__()

        self.on_send = on_send
        self.on_voice_toggle = on_voice_toggle
        self.on_model_change = on_model_change
        self.on_stop = on_stop

        self._state = AssistantState.IDLE
        self._is_generating = False
        self._current_model = settings.default_model.model_id
        self._voice_enabled = settings.voice.enabled
        self._muted = settings.voice.mute

        self._setup_window()
        self._create_widgets()
        self._apply_theme()

    def _setup_window(self) -> None:
        """Configure main window."""
        self.title("Diya AI Assistant")
        self.geometry(f"{settings.gui.window_width}x{settings.gui.window_height}")
        self.minsize(500, 400)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _create_widgets(self) -> None:
        """Create all UI widgets."""
        self._create_top_bar()
        self._create_conversation_area()
        self._create_input_area()
        self._create_status_bar()

    def _create_top_bar(self) -> None:
        """Create top status bar."""
        self.top_frame = ctk.CTkFrame(self, height=60, corner_radius=0)
        self.top_frame.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        self.top_frame.grid_columnconfigure(1, weight=1)

        self.state_indicator = ctk.CTkLabel(
            self.top_frame,
            text="●",
            font=("Segoe UI", 24),
            text_color="#00ff88",
        )
        self.state_indicator.grid(row=0, column=0, padx=20, pady=10)

        model_names = [m.name for m in settings.models]
        self.model_var = ctk.StringVar(value=settings.default_model.name)
        self.model_combo = ctk.CTkComboBox(
            self.top_frame,
            values=model_names,
            variable=self.model_var,
            command=self._on_model_selected,
            width=200,
            height=35,
            font=("Segoe UI", 13),
        )
        self.model_combo.grid(row=0, column=1, padx=10, pady=10, sticky="e")

        self.mic_button = ctk.CTkButton(
            self.top_frame,
            text="🎤",
            width=45,
            height=35,
            font=("Segoe UI", 16),
            command=self._toggle_voice,
            fg_color="#2b2b2b",
            hover_color="#3b3b3b",
        )
        self.mic_button.grid(row=0, column=2, padx=10, pady=10)

        self.mute_button = ctk.CTkButton(
            self.top_frame,
            text="🔇" if self._muted else "🔊",
            width=45,
            height=35,
            font=("Segoe UI", 16),
            command=self._toggle_mute,
            fg_color="#2b2b2b",
            hover_color="#3b3b3b",
        )
        self.mute_button.grid(row=0, column=3, padx=(10, 20), pady=10)

    def _create_conversation_area(self) -> None:
        """Create conversation display area."""
        self.conversation_frame = ctk.CTkFrame(self, corner_radius=0)
        self.conversation_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.conversation_frame.grid_columnconfigure(0, weight=1)
        self.conversation_frame.grid_rowconfigure(0, weight=1)

        self.conversation_text = ctk.CTkTextbox(
            self.conversation_frame,
            font=("Segoe UI", 14),
            wrap="word",
            corner_radius=8,
            border_width=0,
        )
        self.conversation_text.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.conversation_text.configure(state="disabled")

        self.conversation_text.tag_config("user", foreground="#4da6ff", font=("Segoe UI", 14, "bold"))
        self.conversation_text.tag_config("assistant", foreground="#00ff88", font=("Segoe UI", 14, "bold"))
        self.conversation_text.tag_config("system", foreground="#ffaa00", font=("Segoe UI", 12, "italic"))
        self.conversation_text.tag_config("error", foreground="#ff4444", font=("Segoe UI", 12, "italic"))
        self.conversation_text.tag_config("content", foreground="#e0e0e0", font=("Segoe UI", 14))

    def _create_input_area(self) -> None:
        """Create input area at bottom."""
        self.input_frame = ctk.CTkFrame(self, height=100, corner_radius=0)
        self.input_frame.grid(row=2, column=0, sticky="ew", padx=0, pady=0)
        self.input_frame.grid_columnconfigure(0, weight=1)

        self.input_text = ctk.CTkTextbox(
            self.input_frame,
            height=80,
            font=("Segoe UI", 14),
            wrap="word",
            corner_radius=8,
            border_width=1,
            border_color="#3d3d3d",
        )
        self.input_text.grid(row=0, column=0, sticky="ew", padx=(15, 10), pady=10)
        self.input_text.bind("<Return>", self._on_enter)
        self.input_text.bind("<Shift-Return>", lambda e: None)

        buttons_frame = ctk.CTkFrame(self.input_frame, fg_color="transparent")
        buttons_frame.grid(row=0, column=1, padx=(0, 15), pady=10, sticky="ns")

        self.send_button = ctk.CTkButton(
            buttons_frame,
            text="Send",
            width=80,
            height=35,
            font=("Segoe UI", 13, "bold"),
            command=self._send_message,
            fg_color="#007acc",
            hover_color="#005a9e",
        )
        self.send_button.pack(pady=(0, 5))

        self.stop_button = ctk.CTkButton(
            buttons_frame,
            text="Stop",
            width=80,
            height=30,
            font=("Segoe UI", 12),
            command=self._stop_generation,
            fg_color="#cc3333",
            hover_color="#992222",
            state="disabled",
        )
        self.stop_button.pack()

    def _create_status_bar(self) -> None:
        """Create bottom status bar."""
        self.status_frame = ctk.CTkFrame(self, height=30, corner_radius=0)
        self.status_frame.grid(row=3, column=0, sticky="ew", padx=0, pady=0)
        self.status_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            self.status_frame,
            text="Ready - Connect to Ollama to start",
            font=("Segoe UI", 11),
            text_color="#888888",
        )
        self.status_label.grid(row=0, column=0, padx=15, pady=5, sticky="w")

        self.connection_label = ctk.CTkLabel(
            self.status_frame,
            text="● Disconnected",
            font=("Segoe UI", 11),
            text_color="#ff4444",
        )
        self.connection_label.grid(row=0, column=1, padx=15, pady=5, sticky="e")

    def _apply_theme(self) -> None:
        """Apply dark theme."""
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

    def _on_model_selected(self, selection: str) -> None:
        """Handle model selection change."""
        for model in settings.models:
            if model.name == selection:
                self._current_model = model.model_id
                self.on_model_change(model.model_id)
                self._append_system(f"Model changed to: {model.name}")
                break

    def _toggle_voice(self) -> None:
        """Toggle voice input."""
        self._voice_enabled = not self._voice_enabled
        self.on_voice_toggle(self._voice_enabled)
        color = "#00ff88" if self._voice_enabled else "#888888"
        self.mic_button.configure(fg_color=color if self._voice_enabled else "#2b2b2b")

    def _toggle_mute(self) -> None:
        """Toggle mute."""
        self._muted = not self._muted
        self.mute_button.configure(text="🔇" if self._muted else "🔊")
        self._append_system(f"Audio {'muted' if self._muted else 'unmuted'}")

    def _on_enter(self, event) -> None:
        """Handle Enter key in input."""
        if not (event.state & 0x1):
            self._send_message()
            return "break"

    def _send_message(self) -> None:
        """Send user message."""
        text = self.input_text.get("1.0", "end-1c").strip()
        if text and not self._is_generating:
            self.input_text.delete("1.0", "end")
            self._append_user(text)
            self._set_generating(True)
            threading.Thread(target=lambda: asyncio.run(self._async_send(text)), daemon=True).start()

    async def _async_send(self, text: str) -> None:
        """Send message asynchronously."""
        try:
            self.on_send(text)
        except (TypeError, ValueError, AttributeError):
            self.after(0, lambda: self._append_error("Error: callback failed"))
        finally:
            self.after(0, lambda: self._set_generating(False))

    def _stop_generation(self) -> None:
        """Stop current generation."""
        self.on_stop()
        self._set_generating(False)
        self._append_system("Generation stopped")

    def _set_generating(self, generating: bool) -> None:
        """Update UI for generating state."""
        self._is_generating = generating
        self.send_button.configure(state="disabled" if generating else "normal")
        self.stop_button.configure(state="normal" if generating else "disabled")
        self.input_text.configure(state="disabled" if generating else "normal")
        if generating:
            self.set_state(AssistantState.THINKING)

    def set_state(self, state: AssistantState) -> None:
        """Set assistant visual state."""
        self._state = state
        colors = {
            AssistantState.IDLE: "#00ff88",
            AssistantState.LISTENING: "#00aaff",
            AssistantState.THINKING: "#ffaa00",
            AssistantState.SPEAKING: "#ff6600",
            AssistantState.ERROR: "#ff4444",
        }
        color = colors.get(state, "#00ff88")
        self.state_indicator.configure(text_color=color)

        if settings.gui.animations_enabled and state in (AssistantState.LISTENING, AssistantState.THINKING):
            self._animate_indicator(state)
        else:
            self.state_indicator.configure(text="●")

    def _animate_indicator(self, state: AssistantState) -> None:
        """Animate state indicator."""
        frames = ["●", "◐", "◑", "◒", "◓"]
        def animate(idx=0):
            if self._state == state:
                self.state_indicator.configure(text=frames[idx % len(frames)])
                self.after(150, lambda: animate(idx + 1))
        animate()

    def _append_user(self, text: str) -> None:
        """Append user message to conversation."""
        self._append_to_conversation("You", text, "user")

    def _append_assistant(self, text: str) -> None:
        """Append assistant message to conversation."""
        self._append_to_conversation("Diya", text, "assistant")

    def _append_system(self, text: str) -> None:
        """Append system message to conversation."""
        self._append_to_conversation("System", text, "system")

    def _append_error(self, text: str) -> None:
        """Append error message to conversation."""
        self._append_to_conversation("Error", text, "error")

    def _append_to_conversation(self, sender: str, text: str, tag: str) -> None:
        """Append formatted message to conversation area."""
        self.conversation_text.configure(state="normal")
        self.conversation_text.insert("end", f"{sender}: ", tag)
        self.conversation_text.insert("end", f"{text}\n\n", "content")
        self.conversation_text.see("end")
        self.conversation_text.configure(state="disabled")

    def stream_response(self, chunk: str) -> None:
        """Stream response chunk to conversation area."""
        self.conversation_text.configure(state="normal")
        if not hasattr(self, '_streaming_started'):
            self._streaming_started = True
            self.conversation_text.insert("end", "Diya: ", "assistant")
        self.conversation_text.insert("end", chunk, "content")
        self.conversation_text.see("end")
        self.conversation_text.configure(state="disabled")

    def finish_stream(self) -> None:
        """Finish streaming response."""
        self.conversation_text.configure(state="normal")
        self.conversation_text.insert("end", "\n\n", "content")
        self.conversation_text.configure(state="disabled")
        self._streaming_started = False
        self.set_state(AssistantState.IDLE)

    def update_connection_status(self, connected: bool, message: str) -> None:
        """Update connection status display."""
        if connected:
            self.connection_label.configure(text="● Connected", text_color="#00ff88")
        else:
            self.connection_label.configure(text="● Disconnected", text_color="#ff4444")
        self.status_label.configure(text=message)

    def _on_close(self) -> None:
        """Handle window close."""
        self.on_stop()
        self.destroy()

    def run(self) -> None:
        """Start the main loop."""
        self.mainloop()


def create_window(
    on_send: Callable[[str], None],
    on_voice_toggle: Callable[[bool], None],
    on_model_change: Callable[[str], None],
    on_stop: Callable[[], None],
) -> DiyaWindow:
    """Factory function to create the main window."""
    return DiyaWindow(on_send, on_voice_toggle, on_model_change, on_stop)
