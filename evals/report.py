"""Markdown report from the latest finished eval runs → evals/results/latest.md

  uv run python -m evals.report
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from sqlalchemy import text

from evals.run import LADDER
from lexrag.db.session import get_engine

OUT = Path(__file__).parent / "results" / "latest.md"


def latest_runs(mode: str, version: str) -> dict[tuple[str, str], dict]:
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT DISTINCT ON (pipeline, split) id, pipeline, split, summary, config, git_sha, judge_model, finished_at
            FROM eval_runs WHERE mode = :m AND testset_version = :v AND finished_at IS NOT NULL
            ORDER BY pipeline, split, finished_at DESC"""), {"m": mode, "v": version}).mappings().all()
    return {(r["pipeline"], r["split"]): dict(r) for r in rows}


def order(names) -> list[str]:
    names = list(names)
    return [n for n in LADDER if n in names] + sorted(n for n in names if n not in LADDER)


def fmt(v, pct=True) -> str:
    if v is None:
        return "–"
    return f"{v * 100:.1f}" if pct else f"{v:.0f}"


def table(runs: dict, split: str, cols: list[tuple[str, str, bool]], n_key: str = "n") -> str:
    names = order(p for (p, s) in runs if s == split)
    if not names:
        return ""
    lines = ["| Pipeline | " + " | ".join(c[1] for c in cols) + " | n |",
             "|---|" + "---|" * (len(cols) + 1)]
    for name in names:
        o = runs[(name, split)]["summary"]["overall"]
        lines.append(f"| {name} | " + " | ".join(fmt(o.get(k), pct) for k, _, pct in cols) + f" | {o.get(n_key, o.get('n'))} |")
    return "\n".join(lines)


def by_type(runs: dict, split: str, metric: str) -> str:
    names = order(p for (p, s) in runs if s == split)
    types = sorted({t for n in names for t in runs[(n, split)]["summary"]["by_qtype"]})
    if not names:
        return ""
    lines = ["| Pipeline | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for n in names:
        bt = runs[(n, split)]["summary"]["by_qtype"]
        lines.append(f"| {n} | " + " | ".join(fmt(bt.get(t, {}).get(metric)) for t in types) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    parts = [(f"# LexRAG eval report\n\n_Generated {datetime.now():%Y-%m-%d %H:%M} · test set {args.version}. "
              "Scores are percentages; retrieval metrics are over answerable questions only._\n")]
    retr = latest_runs("retrieval", args.version)
    for split in sorted({s for _, s in retr}):
        parts.append(f"## Retrieval ({split})\n")
        parts.append(table(retr, split, [("hit@1", "Hit@1", True), ("hit@5", "Hit@5", True),
                                         ("recall@5", "Recall@5", True), ("mrr", "MRR", True),
                                         ("ndcg@5", "nDCG@5", True), ("retrieval_ms", "ms/query", False)],
                           n_key="n_answerable"))
        parts.append(f"\n**Recall@5 by question type**\n\n{by_type(retr, split, 'recall@5')}\n")

    full = latest_runs("full", args.version)
    for split in sorted({s for _, s in full}):
        judge = next(iter(full.values()))["judge_model"]
        parts.append(f"## End to end ({split}) · judge: {judge}\n")
        parts.append(table(full, split, [
            ("correct_decision", "Answer/refuse correct", True), ("false_refusal", "False refusal", True),
            ("missed_refusal", "Missed refusal", True), ("faithfulness", "Faithfulness", True),
            ("correctness", "Correctness", True), ("citation_support", "Citation support", True),
            ("cited_gold", "Cited gold provision", True), ("grounded", "Grounded", True),
            ("nli_any", "Answers with an NLI flag", True), ("recall@5", "Recall@5", True)]))
        parts.append(f"\n**Correctness by question type**\n\n{by_type(full, split, 'correctness')}\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
