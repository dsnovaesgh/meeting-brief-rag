# Meeting Brief RAG

Turns months of a client's WhatsApp group into a one-page brief for the next meeting: what we promised and have not delivered, what we are waiting for from the client, complaints and churn risks, numbers they mentioned, decisions already made, and questions to ask. **Every point cites the messages behind it**, and code rejects any point whose citations do not check out.

It is a public, simplified version of a tool I run in production for an agency's account team (daily briefs for each client, generated overnight). The two groups here, a bakery and a dental clinic, are fictitious.

## Results

Two client groups, ~950 messages each (5 months), 13 hand-labelled items to find. Meeting on 01/12/2026, 45-day lookback.

| Strategy | Context sent to the model (msgs / chars) | Retrieval recall | Brief recall | Stale citations | Rejected points |
| --- | --- | --- | --- | --- | --- |
| `recent` (last 40 messages) | 80 / 4,428 | 38% | 38% | 0 | 0 |
| `full` (whole 45 days) | 568 / 30,274 | 100% | 100% | 0 | 0 |
| **`hybrid`** (BM25 + embeddings) | **252 / 14,325** | **100%** | **100%** | **0** | **0** |

Latest run: [`evals/results/briefs.md`](evals/results/briefs.md). Example output: [padaria, hybrid](evals/results/brief_padaria_hybrid.md).

What the table says:

- **Looking only at recent messages misses most of what matters.** A late report promised three weeks ago and an art waiting for approval since the 18th were simply not in the context.
- **Hybrid retrieval gets everything with less than half the context of "send it all".** That is the gap that grows with real groups, which run to thousands of messages.
- **Zero hallucinated sources.** Every cited id existed in the context. When the model invents one, the point is dropped and counted, never shown.

Two honest notes. First, the eval set is small and I wrote it. Second, the first retrieval run found 12 of 13 items; it missed an outdated-ad complaint ("customers keep asking for a product we stopped making"). I added one section query for that pattern, which is common in agency work, and the code marks that change.

## How it works

```mermaid
flowchart LR
    A[WhatsApp export] --> B[parse<br/>stable ids m1..mN]
    B --> C[45-day window]
    C --> D{retrieve}
    D -->|BM25| E[RRF fusion<br/>one query per section]
    D -->|embeddings| E
    E --> F[+ neighbours of each hit<br/>+ last 48 hours]
    F --> G[Claude writes JSON:<br/>point + source ids]
    G --> H[validate: ids exist<br/>and were in context]
    H --> I[brief.md]
    H -. invalid .-> X[dropped + counted]
```

- **Retrieval:** a BM25 implementation (no dependencies) and multilingual sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2` via fastembed, running locally on CPU, no API), fused with reciprocal rank fusion. Each hit brings two messages either side, because a group message rarely makes sense alone. In production the same idea runs on Postgres + pgvector.
- **Generation:** one call. The model returns JSON with a list of `{point, sources}` per section, and is told to keep only items still open at the meeting date.
- **Validation in code:** a point needs at least one source, and every source must be a message that was actually in the context. Messages are wrapped as data, and instructions written inside the group are ignored.

## Evals

[`evals/gold.json`](evals/gold.json) labels the items per group (late promises, pending approvals, complaints, churn risk, numbers, decisions) with the phrases that prove them. [`evals/run_evals.py`](evals/run_evals.py) measures:

- **Retrieval recall:** did a message proving the item reach the model? No LLM needed, and it runs in CI.
- **Brief recall:** does the brief cite one of those messages?
- **Stale citations:** promises, pending items or alerts that cite an old thread already resolved (the noise generator plants a few: a report delivered in September, an approved art, a fixed bug). Should be 0.
- **Rejected points:** citations outside the context.

The noise comes from [`data/make_history.py`](data/make_history.py): five months of "bom dia", product-of-the-day posts and media, interleaved by timestamp with the hand-written signal. It is seeded, so every run produces the same files.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dense]"
python data/make_history.py

pytest -q
python evals/run_evals.py --retrieval-only          # no LLM, seconds
python evals/run_evals.py                           # briefs via local `claude -p`
BR_BACKEND=anthropic python evals/run_evals.py      # or the Anthropic API

python -m briefrag data/groups/padaria_full.txt --date 2026-12-01
```

## Layout

```
src/briefrag/
  parse.py      WhatsApp export -> messages with ids
  retrieve.py   recent | full | hybrid (BM25 + embeddings + RRF)
  brief.py      prompt, JSON parsing, citation validation, markdown
  llm.py        claude-cli and anthropic backends
data/           hand-written groups + seeded noise generator
evals/          gold labels, runner, results
tests/          offline tests (fake model)
```

## Related

- [lead-qualifier-agent](https://github.com/dsnovaesgh/lead-qualifier-agent): WhatsApp sales agent, LangGraph + evals
- [ads-guardrail-engine](https://github.com/dsnovaesgh/ads-guardrail-engine): LLM proposes ad changes, deterministic guardrails decide
- [pg-health-monitor](https://github.com/dsnovaesgh/pg-health-monitor): read-only Postgres/Supabase health checks, tested against real Postgres
- [agent-ops-kit](https://github.com/dsnovaesgh/agent-ops-kit): multi-agent follow-up on the Claude Agent SDK, custom MCP server, guard hooks, evals
- [chatwoot-agent-bot](https://github.com/dsnovaesgh/chatwoot-agent-bot): AI agent for Chatwoot inboxes, tested against a real Chatwoot in CI

## License

MIT
