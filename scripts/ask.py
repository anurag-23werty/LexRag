"""Ask LexRAG a question.

  uv run python scripts/ask.py "What is the punishment for murder?"
  uv run python scripts/ask.py "Is an email admissible as evidence?" --pipeline step5_parent_child --show-sources
  uv run python scripts/ask.py "..." --json
"""
from __future__ import annotations

import argparse
import json
import textwrap

from lexrag.generation.service import RAGService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--pipeline", default="full")
    ap.add_argument("--show-sources", action="store_true")
    ap.add_argument("--trace", action="store_true", help="show route, query variants and CRAG grades")
    ap.add_argument("--json", action="store_true", help="print the GroundedAnswer as JSON")
    args = ap.parse_args()

    result = RAGService(args.pipeline).answer(args.question)
    a = result.answer
    if args.json:
        print(json.dumps(a.model_dump(), indent=2, ensure_ascii=False))
        return

    print(f"\nQ: {args.question}   [{result.pipeline}]\n")
    print(textwrap.fill(a.answer, 100))
    print(f"\nanswerable={a.answerable}  grounded={a.grounded}  confidence={a.confidence}  "
          f"citations={len(a.citations)}  dropped={a.dropped_citations}  attempts={a.attempts}")
    for c in a.citations:
        print(f'  [{c.marker}] {c.reference:28s} match={c.match_score:5.1f}  "{textwrap.shorten(c.quote, 90)}"')
    g = result.generation
    print(f"\n{result.timings['total']:.1f}s total · {g.llm_calls} LLM call(s) · "
          f"{g.input_tokens} in / {g.output_tokens} out tokens")
    q = result.query_stats
    if q.calls or q.cache_hits:
        print(f"query side: {q.calls} call(s), {q.cache_hits} cached · route={result.trace.get('route')} "
              f"attempts={result.trace.get('attempts')}" + (" · refused by CRAG" if result.trace.get("refused_by") else ""))
    if args.trace:
        print("\nTrace:\n" + json.dumps(result.trace, indent=2, ensure_ascii=False, default=str))
    if args.show_sources:
        print("\nSources (prompt order):")
        for i, ch in enumerate(result.chunks, 1):
            print(f"  {i}. {', '.join(ch.refs)}  — {textwrap.shorten(ch.content, 100)}")


if __name__ == "__main__":
    main()
