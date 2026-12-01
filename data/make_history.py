"""Mix ~5 months of routine chatter (and some old, already-resolved threads) to each
hand-written group, so retrieval has to find the signal in realistic noise.

Deterministic (fixed seed): running it again produces the same files.

    python data/make_history.py   ->  data/groups/<name>_full.txt
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent / "groups"
START, END = date(2026, 7, 1), date(2026, 11, 30)

GROUPS = {
    "padaria": {
        "client": ["Seu Jorge", "Lúcia (Padaria)"],
        "agency": ["Marina (Agência)", "Rafa (Agência)"],
        "client_lines": [
            "Bom dia", "Bom dia pessoal", "Hoje tem pão de queijo saindo às 10h", "Hoje tem sonho de creme",
            "Hoje tem broa de milho", "Hoje tem pão de batata", "<Mídia oculta>", "Foto da vitrine",
            "Movimento bom hoje", "Bom fim de semana", "Bom almoço a todos", "Obrigado", "Ok", "Rs",
            "Chegou fornada nova de baguete", "Amanhã abrimos às 6h",
        ],
        "agency_lines": [
            "Bom dia!", "Posto no story", "Story publicado", "Anotado", "Boa!", "Ficou ótima",
            "<Mídia oculta>", "Post de hoje no ar", "Obrigado por avisar", "Combinado", "Bom fim de semana!",
        ],
        # Old threads that were opened AND closed. They must not show up as open items.
        "resolved": [
            [("Seu Jorge", "Marina, me manda o relatório de setembro?"),
             ("Marina (Agência)", "Mando até sexta, Seu Jorge"),
             ("Marina (Agência)", "<Mídia oculta>"),
             ("Marina (Agência)", "Segue o relatório de setembro, como combinado")],
            [("Lúcia (Padaria)", "O anúncio está com o endereço antigo da loja"),
             ("Rafa (Agência)", "Corrigido, Lúcia. Já está com o endereço novo")],
            [("Rafa (Agência)", "Seu Jorge, segue a arte da Black Friday para aprovar"),
             ("Seu Jorge", "Aprovado, pode subir")],
        ],
    },
    "clinica": {
        "client": ["Dra. Paula", "Bia (Recepção)"],
        "agency": ["Marina (Agência)", "Rafa (Agência)"],
        "client_lines": [
            "Bom dia", "Bom dia pessoal", "<Mídia oculta>", "Agenda cheia hoje", "Paciente remarcou",
            "Chegaram contatos novos hoje", "Bom almoço", "Bom fim de semana pessoal", "Obrigada", "Ok",
            "Plantão de sábado confirmado", "A cadeira 1 voltou da manutenção",
        ],
        "agency_lines": [
            "Bom dia!", "Ótimo", "Anotado", "Combinado", "Post de hoje no ar", "<Mídia oculta>",
            "Obrigada por avisar", "Bom fim de semana!",
        ],
        "resolved": [
            [("Dra. Paula", "Marina, o formulário do site não está chegando no e-mail"),
             ("Marina (Agência)", "Verificando, Dra."),
             ("Marina (Agência)", "Resolvido, Dra. Era o filtro de spam. Já está chegando")],
            [("Rafa (Agência)", "Dra., segue o vídeo de ortodontia para aprovar"),
             ("Dra. Paula", "Aprovado")],
        ],
    },
}


def make(name: str, cfg: dict, rng: random.Random) -> list[str]:
    lines: list[str] = []
    resolved = list(cfg["resolved"])
    days = (END - START).days
    resolved_days = sorted(rng.sample(range(5, days - 5), len(resolved)))
    for offset in range(days + 1):
        day = START + timedelta(days=offset)
        if day.weekday() == 6 and rng.random() < 0.7:
            continue
        t = datetime(day.year, day.month, day.day, 8, 0)
        for _ in range(rng.randint(4, 9)):
            t += timedelta(minutes=rng.randint(5, 90))
            if rng.random() < 0.6:
                who, text = rng.choice(cfg["client"]), rng.choice(cfg["client_lines"])
            else:
                who, text = rng.choice(cfg["agency"]), rng.choice(cfg["agency_lines"])
            lines.append(f"{t:%d/%m/%Y %H:%M} - {who}: {text}")
        if offset in resolved_days:
            for who, text in resolved[resolved_days.index(offset)]:
                t += timedelta(minutes=rng.randint(3, 40))
                lines.append(f"{t:%d/%m/%Y %H:%M} - {who}: {text}")
    return lines


def main() -> None:
    for name, cfg in GROUPS.items():
        rng = random.Random(f"seed-{name}")
        history = make(name, cfg, rng)
        recent = (HERE / f"{name}.txt").read_text().strip().splitlines()
        # Interleave by timestamp, like a real group: noise keeps flowing around the signal.
        merged = sorted(history + recent, key=lambda line: datetime.strptime(line[:16], "%d/%m/%Y %H:%M"))
        (HERE / f"{name}_full.txt").write_text("\n".join(merged) + "\n")
        print(f"{name}: {len(history)} history + {len(recent)} recent = {len(history) + len(recent)} messages")


if __name__ == "__main__":
    main()
