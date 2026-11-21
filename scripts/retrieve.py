"""Inspect retrieval for one query across pipelines.

  uv run python scripts/retrieve.py "what is the punishment for murder"
  uv run python scripts/retrieve.py "right to life" --pipelines baseline,full --show-text
  uv run python scripts/retrieve.py "theft" --acts bns
"""
from __future__ import annotations

import argparse

from lexrag.retrieval.pipeline import list_pipelines, load_pipeline
from lexrag.retrieval.types import Filters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--pipelines", default="baseline,step1_structure,step2_hybrid,step3_rerank,full")
    ap.add_argument("--acts", default=None, help="comma-separated act filter, e.g. bns,bnss")
    ap.add_argument("--show-text", action="store_true")
    args = ap.parse_args()

    names = list_pipelines() if args.pipelines == "all" else args.pipelines.split(",")
    filters = Filters(acts=args.acts.split(",")) if args.acts else None
    embedder = None
    print(f"Q: {args.query}\n")
    for name in names:
        pipe = load_pipeline(name, embedder=embedder)
        chunks = pipe.retrieve(args.query, filters)
        embedder = pipe.embedder  # share the embedding cache client
        ms = sum(pipe.last_timings.values()) * 1000
        print(f"[{name}] {pipe.config.description}  ({ms:.0f} ms)")
        for i, c in enumerate(chunks, 1):
            ranks = " ".join(f"{k}={v}" for k, v in c.ranks.items())
            print(f"  {i}. {', '.join(c.refs):40s} score={c.score:.3f}  {ranks}")
            if args.show_text:
                print("     " + c.content[:200].replace("\n", " ") + "…")
        print()


if __name__ == "__main__":
    main()
