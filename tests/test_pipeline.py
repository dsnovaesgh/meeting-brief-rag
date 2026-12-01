import json
from datetime import datetime

from briefrag.brief import generate, parse_and_validate
from briefrag.parse import parse
from briefrag.retrieve import BM25, select

CHAT = """\
01/11/2026 09:00 - Ana (Agência): Bom dia
01/11/2026 09:05 - Cliente: Preciso que vocês corrijam o telefone do anúncio
01/11/2026 09:06 - Cliente: Está com o número antigo
e o endereço também
02/11/2026 10:00 - Ana (Agência): Te mando o relatório até sexta
02/11/2026 10:01 - Cliente: <Mídia oculta>
"""


def msgs():
    return parse(CHAT)


def test_parse_ids_authors_and_multiline():
    m = msgs()
    assert [x.id for x in m] == ["m1", "m2", "m3", "m4", "m5"]
    assert m[1].author == "Cliente"
    assert m[2].text == "Está com o número antigo\ne o endereço também"
    assert m[4].is_media


def test_bm25_ranks_the_relevant_message_first():
    texts = [x.text for x in msgs()]
    scores = BM25(texts).scores("relatório")
    assert max(range(len(scores)), key=scores.__getitem__) == 3


def test_select_strategies_skip_media_and_respect_window():
    now = datetime(2026, 11, 3, 8)
    for strategy in ("recent", "full"):
        ctx = select(msgs(), strategy, now)
        assert all(not m.is_media for m in ctx)
    hyb = select(msgs(), "hybrid", now, use_dense=False)
    assert "m4" in {m.id for m in hyb}
    assert select(msgs(), "full", datetime(2027, 6, 1)) == []  # outside the 45-day window


def test_validation_drops_points_with_invented_or_missing_sources():
    ctx = msgs()[:4]
    raw = json.dumps({
        "our_promises": [{"point": "Relatório prometido para sexta", "sources": ["m4"]}],
        "client_pending": [{"point": "Inventado", "sources": ["m999"]}],
        "alerts": [{"point": "Sem fonte", "sources": []}],
    })
    b = parse_and_validate("Sure! " + raw, ctx)
    assert [p.text for p in b.sections["our_promises"]] == ["Relatório prometido para sexta"]
    assert b.sections["client_pending"] == [] and b.sections["alerts"] == []
    assert len(b.dropped) == 2 and b.dropped[0]["invalid"] == ["m999"]


def test_source_outside_context_is_rejected_even_if_it_exists():
    ctx = msgs()[:2]  # m4 exists in the chat but was not given to the model
    b = parse_and_validate(json.dumps({"our_promises": [{"point": "x", "sources": ["m4"]}]}), ctx)
    assert b.sections["our_promises"] == [] and b.dropped


def test_generate_with_fake_backend_and_markdown():
    class Fake:
        name = "fake"

        def complete(self, system, user):
            assert "<group_messages>" in user and "[m2]" in user
            return json.dumps({"client_pending": [{"point": "Corrigir telefone", "sources": ["m2", "m3"]}]})

    m = msgs()
    b = generate(m, datetime(2026, 11, 3), Fake())
    md = b.to_markdown({x.id: x for x in m}, "Pauta")
    assert "Corrigir telefone [m2 (01/11), m3 (01/11)]" in md
    assert "Nada em aberto." in md
