"""python -m briefrag data/groups/padaria_full.txt --date 2026-12-01 [--strategy hybrid]"""

from __future__ import annotations

import argparse
from datetime import datetime

from .brief import generate
from .llm import get_backend
from .parse import load
from .retrieve import select


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chat", help="WhatsApp export (.txt)")
    ap.add_argument("--date", required=True, help="meeting date, YYYY-MM-DD")
    ap.add_argument("--strategy", default="hybrid", choices=["recent", "full", "hybrid"])
    ap.add_argument("--backend", default=None, choices=["claude-cli", "anthropic"])
    args = ap.parse_args()

    msgs = load(args.chat)
    meeting = datetime.fromisoformat(args.date).replace(hour=8)
    context = select(msgs, args.strategy, meeting)
    brief = generate(context, meeting, get_backend(args.backend))
    print(brief.to_markdown({m.id: m for m in msgs}, f"Pauta da reunião, {meeting:%d/%m/%Y}"))
    if brief.dropped:
        print(f"\n_{len(brief.dropped)} ponto(s) descartado(s) por citação inválida._")


if __name__ == "__main__":
    main()
