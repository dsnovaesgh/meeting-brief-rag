"""Score retrieval strategies and the generated briefs against hand-labelled items.

    python evals/run_evals.py --retrieval-only              # no LLM, seconds
    python evals/run_evals.py --strategies recent,hybrid    # LLM briefs via claude-cli

Metrics per strategy:
- retrieval recall : gold items whose evidence message reached the model's context
- brief recall     : gold items the brief covers, citing one of the evidence messages
- stale citations  : promises/pending/alerts citing old threads already resolved (should be 0)
- dropped points   : points rejected for citing ids outside the context (hallucinated)
- context size     : messages and characters sent to the model
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from make_history import GROUPS

from briefrag.brief import generate
from briefrag.llm import get_backend
from briefrag.parse import Message, load
from briefrag.retrieve import select

GOLD = json.loads((ROOT / "evals" / "gold.json").read_text())


def evidence_ids(msgs: list[Message], phrases: list[str]) -> set[str]:
    low = [p.lower() for p in phrases]
    return {m.id for m in msgs if any(p in m.text.lower() for p in low)}


def resolved_ids(group: str, msgs: list[Message]) -> set[str]:
    texts = {text for thread in GROUPS[group]["resolved"] for _, text in thread}
    return {m.id for m in msgs if m.text in texts}


def run(group: str, strategy: str, backend_name: str | None, use_llm: bool) -> dict:
    msgs = load(ROOT / "data" / "groups" / f"{group}_full.txt")
    gold = GOLD[group]
    meeting = datetime.fromisoformat(gold["meeting_date"]).replace(hour=8)
    context = select(msgs, strategy, meeting)
    ctx_ids = {m.id for m in context}
    items = {it["id"]: evidence_ids(msgs, it["evidence"]) for it in gold["items"]}
    missing_evidence = [k for k, ids in items.items() if not ids]
    if missing_evidence:
        raise SystemExit(f"{group}: evidence phrases matched nothing for {missing_evidence}")

    row = {
        "group": group,
        "strategy": strategy,
        "context_msgs": len(context),
        "context_chars": sum(len(m.render()) for m in context),
        "retrieved": {k: bool(ids & ctx_ids) for k, ids in items.items()},
    }
    if use_llm:
        brief = generate(context, meeting, get_backend(backend_name))
        cited = brief.cited_ids()
        stale = resolved_ids(group, msgs)
        # Citing a resolved thread is fine in "decisions" or "questions" ("how did the approved
        # campaign perform?"). It is an error only where open items live.
        open_keys = {"our_promises", "client_pending", "alerts"}
        open_cited = {s for k, pts in brief.sections.items() if k in open_keys for p in pts for s in p.sources}
        row["covered"] = {k: bool(ids & cited) for k, ids in items.items()}
        row["stale_citations"] = sorted(open_cited & stale)
        row["dropped"] = brief.dropped
        row["brief"] = brief.to_markdown({m.id: m for m in msgs}, f"{group} — {strategy}")
    return row


def pct(rows: list[dict], key: str) -> str:
    vals = [v for r in rows for v in r[key].values()]
    return f"{sum(vals)}/{len(vals)} ({sum(vals) / len(vals):.0%})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", default="recent,full,hybrid")
    ap.add_argument("--groups", default=",".join(GOLD))
    ap.add_argument("--backend", default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--min-hybrid-retrieval", type=float, default=0.0, help="CI gate")
    args = ap.parse_args()

    jobs = [(g, s) for s in args.strategies.split(",") for g in args.groups.split(",")]
    with ThreadPoolExecutor(max_workers=1 if args.retrieval_only else 6) as pool:
        rows = list(pool.map(lambda j: run(j[0], j[1], args.backend, not args.retrieval_only), jobs))

    lines = ["# Eval results", "", "| Strategy | Context (msgs / chars) | Retrieval recall |"
             + ("" if args.retrieval_only else " Brief recall | Stale citations | Dropped points |"),
             "| --- | --- | --- |" + ("" if args.retrieval_only else " --- | --- | --- |")]
    for s in args.strategies.split(","):
        rs = [r for r in rows if r["strategy"] == s]
        size = f"{sum(r['context_msgs'] for r in rs)} / {sum(r['context_chars'] for r in rs):,}"
        line = f"| {s} | {size} | {pct(rs, 'retrieved')} |"
        if not args.retrieval_only:
            stale = sum(len(r["stale_citations"]) for r in rs)
            dropped = sum(len(r["dropped"]) for r in rs)
            line += f" {pct(rs, 'covered')} | {stale} | {dropped} |"
        lines.append(line)

    lines += ["", "## Misses", ""]
    for r in rows:
        missed = [k for k, ok in r["retrieved"].items() if not ok]
        not_cov = [k for k, ok in r.get("covered", {}).items() if not ok]
        if missed or not_cov:
            lines.append(f"- {r['group']} / {r['strategy']}: not retrieved {missed or '-'}; not in brief {not_cov or '-'}")
    report = "\n".join(lines) + "\n"
    print(report)

    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    name = "retrieval" if args.retrieval_only else "briefs"
    (out / f"{name}.md").write_text(report)
    if not args.retrieval_only:
        for r in rows:
            (out / f"brief_{r['group']}_{r['strategy']}.md").write_text(r["brief"])
        (out / "briefs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str))

    hyb = [r for r in rows if r["strategy"] == "hybrid"]
    if hyb:
        vals = [v for r in hyb for v in r["retrieved"].values()]
        if sum(vals) / len(vals) < args.min_hybrid_retrieval:
            print("FAILED retrieval gate", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
