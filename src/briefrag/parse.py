"""Parse a WhatsApp chat export (Android format) into messages with stable ids."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

LINE = re.compile(r"^(\d{2}/\d{2}/\d{4}),? (\d{2}:\d{2}) - ([^:]+): (.*)$")
MEDIA = "<Mídia oculta>"


@dataclass(frozen=True)
class Message:
    id: str
    at: datetime
    author: str
    text: str

    @property
    def is_media(self) -> bool:
        return self.text.strip() == MEDIA

    def render(self) -> str:
        return f"[{self.id}] {self.at:%d/%m %H:%M} {self.author}: {self.text}"


def parse(text: str) -> list[Message]:
    msgs: list[Message] = []
    for raw in text.splitlines():
        m = LINE.match(raw)
        if m:
            day, hm, author, body = m.groups()
            at = datetime.strptime(f"{day} {hm}", "%d/%m/%Y %H:%M")
            msgs.append(Message(f"m{len(msgs) + 1}", at, author.strip(), body))
        elif msgs and raw.strip():  # continuation of a multi-line message
            last = msgs[-1]
            msgs[-1] = Message(last.id, last.at, last.author, last.text + "\n" + raw)
        # anything else (system lines, blanks before the first message) is ignored
    return msgs


def load(path: str | Path) -> list[Message]:
    return parse(Path(path).read_text(encoding="utf-8"))
