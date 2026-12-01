"""Pick which messages go into the model's context.

Strategies (compared in evals/):
- recent : the last N messages. Cheap, and blind to anything older.
- full   : the whole lookback window. Upper bound on recall, most tokens.
- hybrid : BM25 + dense embeddings fused with reciprocal rank fusion, one query per
           brief section, plus neighbours of each hit and the last 48 hours.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timedelta

from .parse import Message

# What each section of the brief looks for. Plain Portuguese, the way people write in groups.
SECTION_QUERIES = {
    "our_promises": "vou enviar mando até sexta te envio segunda prometido entrego fica pronta atrasou desculpa cadê",
    "client_pending": "preciso da aprovação aprovar arte conseguiu ver aguardando esperando fotos mandar retorno",
    "alerts": "reclamação problema perguntando não fazemos não aceita mudamos número cancelar mais barato "
    "conversar sobre isso fechar recesso",
    # Added after the first eval run missed an outdated-ad complaint: leads arriving with the
    # wrong question is the most common sign that an ad says something it should not.
    "ad_issues": "anúncio anúncios fala disso leads mensagens perguntando preço ligando instagram google",
    "numbers": "resultado vendas encomendas agendadas fecharam por cento acima aumento",
    "decisions": "aprovado pode subir pausar pausada verba decidido combinado orçamento",
}

STOP = {
    "a", "o", "e", "de", "da", "do", "das", "dos", "em", "no", "na", "nos",
    "nas", "um", "uma", "para", "pra", "pro", "por", "com", "que", "se", "é", "ser",
    "ta", "tá", "já", "mais", "muito", "hoje", "bom", "dia", "boa", "tarde", "pessoal", "ok",
    "obrigado", "obrigada", "vou", "ainda",
}


def _tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", t) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [_tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = _tokens(query)
        out = []
        for d in self.docs:
            tf = Counter(d)
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class Dense:
    """Multilingual sentence embeddings via fastembed (ONNX, runs locally, no API)."""

    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    _model = None

    def __init__(self, docs: list[str]):
        import numpy as np

        if Dense._model is None:
            from fastembed import TextEmbedding

            Dense._model = TextEmbedding(self.MODEL)
        self.np = np
        self.vecs = self._norm(np.array(list(Dense._model.embed(docs))))

    def _norm(self, a):
        return a / self.np.linalg.norm(a, axis=-1, keepdims=True)

    def scores(self, query: str) -> list[float]:
        q = self._norm(self.np.array(list(Dense._model.embed([query])))[0])
        return (self.vecs @ q).tolist()


def _ranks(scores: list[float], top: int) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top]


def window(msgs: list[Message], now: datetime, days: int = 45) -> list[Message]:
    return [m for m in msgs if now - timedelta(days=days) <= m.at <= now]


def recent(msgs: list[Message], n: int = 40) -> list[Message]:
    return [m for m in msgs if not m.is_media][-n:]


def hybrid(
    msgs: list[Message],
    now: datetime,
    top_k: int = 10,
    neighbours: int = 2,
    use_dense: bool = True,
) -> list[Message]:
    pool = [m for m in msgs if not m.is_media]
    texts = [m.text for m in pool]
    rankers = [BM25(texts)]
    if use_dense:
        try:
            rankers.append(Dense(texts))
        except ImportError:
            pass  # fastembed not installed: BM25 only
    picked: set[int] = set()
    for query in SECTION_QUERIES.values():
        fused: Counter = Counter()
        for r in rankers:
            for rank, i in enumerate(_ranks(r.scores(query), top_k * 3)):
                fused[i] += 1 / (60 + rank)  # reciprocal rank fusion
        for i, _ in fused.most_common(top_k):
            picked.update(range(max(0, i - neighbours), min(len(pool), i + neighbours + 1)))
    cutoff = now - timedelta(hours=48)
    picked.update(i for i, m in enumerate(pool) if m.at >= cutoff)
    return [pool[i] for i in sorted(picked)]


def select(msgs: list[Message], strategy: str, now: datetime, use_dense: bool = True) -> list[Message]:
    msgs = window(msgs, now)
    if strategy == "recent":
        return recent(msgs)
    if strategy == "full":
        return [m for m in msgs if not m.is_media]
    if strategy == "hybrid":
        return hybrid(msgs, now, use_dense=use_dense)
    raise ValueError(f"unknown strategy: {strategy}")
