"""Conversation state and Markdown transcript export for interactive chat."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ChatSession:
    """Tracks system prompt, active model, and turn-by-turn message history."""

    model: str
    system_prompt: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        """Append a completed user/assistant exchange to history."""
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})

    def build_messages(self, next_user_prompt: str | None = None) -> list[dict[str, str]]:
        """Build the full message list including optional system prompt and next prompt."""
        messages: list[dict[str, str]] = []
        if self.system_prompt and self.system_prompt.strip():
            messages.append({"role": "system", "content": self.system_prompt.strip()})
        messages.extend(self.history)
        if next_user_prompt is not None:
            messages.append({"role": "user", "content": next_user_prompt})
        return messages

    def clear(self) -> None:
        """Clear turn history while keeping the system prompt and model."""
        self.history.clear()

    def to_markdown(self) -> str:
        """Render the current conversation as a readable Markdown transcript."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines = [
            f"# Grok Chat Transcript (`{self.model}`)",
            "",
            f"- Exported: {timestamp}",
        ]
        if self.system_prompt and self.system_prompt.strip():
            lines.append(f"- System Prompt: `{self.system_prompt.strip()}`")
        lines.append("")

        if not self.history:
            lines.append("_No messages yet._")
            return "\n".join(lines) + "\n"

        for msg in self.history:
            heading = "## User" if msg["role"] == "user" else "## Assistant"
            lines.extend([heading, "", msg["content"], ""])
        return "\n".join(lines)

    def save_markdown(self, target_path: str | Path) -> Path:
        """Write the Markdown transcript to disk and return the resolved path."""
        path = Path(target_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")
        return path
