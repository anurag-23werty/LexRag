"""Phase 3 exit check: 10 in-scope questions + 2 out-of-scope, end to end.

  uv run python scripts/smoke_generation.py --pipeline full
Writes data/smoke/<pipeline>.jsonl. Not an eval (that's Phase 4) — a sanity check that every answer is
valid structured output with verified citations, and that out-of-scope questions are refused.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lexrag.generation.service import RAGService

# (question, refs that would answer it; empty = out of scope → must refuse)
QUESTIONS: list[tuple[str, set[str]]] = [
    ("What is the punishment for murder?", {"bns/section-103"}),
    ("What does Article 21 of the Constitution guarantee?", {"constitution/article-21"}),
    ("Is an electronic record admissible as evidence?", {"bsa/section-61", "bsa/section-63"}),
    ("Within how many hours must an arrested person be produced before a Magistrate?",
     {"bnss/section-58", "constitution/article-22"}),
    ("What are the fundamental duties of citizens?", {"constitution/article-51a"}),
    ("What is the punishment for theft?", {"bns/section-303"}),
    ("Can a confession made to a police officer be proved against the accused?", {"bsa/section-23"}),
    ("On what grounds can the President proclaim a national emergency?", {"constitution/article-352"}),
    ("Can information about a cognizable offence be given to the police electronically?", {"bnss/section-173"}),
    ("How does the Bharatiya Nyaya Sanhita define a child?", {"bns/section-2"}),
    ("What is the GST rate on passenger cars?", set()),
    ("Who won the 2023 Cricket World Cup?", set()),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="full")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (API rate limits)")
    args = ap.parse_args()

    service = RAGService(args.pipeline)
    out_dir = Path("data/smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'#':>2}  {'retrieved':9s} {'answerable':10s} {'grounded':8s} {'cites':5s} {'drop':4s} "
          f"{'ins':3s} {'cited-ok':8s} {'secs':>5s}  question")
    for i, (q, gold) in enumerate(QUESTIONS, 1):
        r = service.answer(q)
        a = r.answer
        retrieved = {ref for c in r.chunks for ref in c.refs}
        cited = {c.ref for c in a.citations}
        in_scope = bool(gold)
        row = {
            "question": q, "gold_refs": sorted(gold), "in_scope": in_scope,
            "retrieved_hit": bool(gold & retrieved) if in_scope else None,
            "cited_hit": bool(gold & cited) if in_scope else None,
            "correct_refusal": (not a.answerable) if not in_scope else None,
            "answer": a.model_dump(), "timings": r.timings,
            "tokens": {"in": r.generation.input_tokens, "out": r.generation.output_tokens},
        }
        rows.append(row)
        ok = lambda v: "-" if v is None else ("yes" if v else "NO")
        print(f"{i:>2}  {ok(row['retrieved_hit']):9s} {a.answerable!s:10s} {a.grounded!s:8s} "
              f"{len(a.citations):<5d} {a.dropped_citations:<4d} {a.markers_inserted:<3d} "
              f"{ok(row['cited_hit'] if in_scope else row['correct_refusal']):8s} {r.timings['total']:5.1f}  {q[:60]}")
        time.sleep(args.pause)

    path = out_dir / f"{args.pipeline}.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    print(f"\nin-scope: retrieved {sum(r['retrieved_hit'] for r in ins)}/{len(ins)}, "
          f"grounded {sum(r['answer']['grounded'] for r in ins)}/{len(ins)}, "
          f"cited the right provision {sum(r['cited_hit'] for r in ins)}/{len(ins)}")
    print(f"out-of-scope: refused {sum(r['correct_refusal'] for r in outs)}/{len(outs)}")
    print(f"→ {path}")


if __name__ == "__main__":
    main()
