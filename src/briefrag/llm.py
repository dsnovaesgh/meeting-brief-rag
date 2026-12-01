"""LLM backends: complete(system, user) -> text.

- claude-cli: local `claude -p` (Claude Code login/subscription, no API key)
- anthropic : Anthropic API (ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Protocol


class Backend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class ClaudeCLIBackend:
    name = "claude-cli"

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("BR_CLI_MODEL", "sonnet")
        self.binary = os.getenv("BR_CLAUDE_BIN") or shutil.which("claude") or "claude"

    def complete(self, system: str, user: str) -> str:
        cmd = [
            self.binary, "-p", user,
            "--system-prompt", system,
            "--model", self.model,
            "--output-format", "json",
            "--tools", "",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--no-session-persistence",
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)
        return json.loads(out.stdout)["result"]


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("BR_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def get_backend(name: str | None = None) -> Backend:
    name = name or os.getenv("BR_BACKEND", "claude-cli")
    if name == "claude-cli":
        return ClaudeCLIBackend()
    if name == "anthropic":
        return AnthropicBackend()
    raise ValueError(f"unknown backend: {name}")
