"""Index the statute corpus.

Examples
  uv run python scripts/ingest.py --dry-run
  uv run python scripts/ingest.py --strategies structure_aware --context structural
  uv run python scripts/ingest.py --strategies fixed,recursive,structure_aware,parent_child
  uv run python scripts/ingest.py --acts bns --strategies structure_aware --context llm --limit 20
"""
from __future__ import annotations

import argparse
import statistics
import time

from lexrag.ingestion.chunkers import STRATEGIES, chunk
from lexrag.ingestion.contextualize import MODES, contextualize
from lexrag.ingestion.corpus import CORPUS_DIR, SOURCES
from lexrag.ingestion.indexer import upsert_document, write_chunks
from lexrag.ingestion.structure import ACTS, parse_statute
from lexrag.utils.config_loader import load_config


def index_version(strategy: str, context: str, version: str) -> str:
    suffix = {"none": "", "structural": "+ctx_struct", "llm": "+ctx_llm"}[context]
    return f"{strategy}{suffix}@{version}"


def main() -> None:
    cfg = load_config().get("ingestion", {})
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default=",".join(ACTS))
    ap.add_argument("--strategies", default="structure_aware")
    ap.add_argument("--context", default="none", choices=MODES)
    ap.add_argument("--version", default=cfg.get("version", "v1"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N provisions per act (testing)")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="delete this index version for the act first")
    ap.add_argument("--dry-run", action="store_true", help="parse + chunk only, print stats")
    args = ap.parse_args()

    acts = args.acts.split(",")
    strategies = args.strategies.split(",")
    params = cfg.get("chunking", {})
    embedder = None

    for act in acts:
        path = CORPUS_DIR / f"{act}.pdf"
        provisions = parse_statute(path, act)
        if args.limit:
            provisions = provisions[: args.limit]
        by_ref = {p.ref: p for p in provisions}
        title, url = SOURCES[act]
        doc_id = None if args.dry_run else upsert_document(
            path=path, doc_type="statute", act=act, title=title, source_url=url,
            file_path=f"statutes/{act}/{path.name}",
        )

        for strategy in strategies:
            if strategy not in STRATEGIES:
                raise SystemExit(f"unknown strategy {strategy}")
            t0 = time.time()
            chunks = chunk(provisions, strategy, **params.get(strategy, {}))
            searchable = [c for c in chunks if not c.is_parent]
            lens = [len(c.content) for c in searchable]
            version = index_version(strategy, args.context, args.version)
            print(f"{act:13s} {version:32s} provisions={len(provisions):4d} chunks={len(chunks):5d} "
                  f"median={int(statistics.median(lens))} max={max(lens)}", flush=True)
            if args.dry_run:
                continue

            contextualize(chunks, by_ref, args.context)
            vectors = None
            if not args.no_embed:
                if embedder is None:
                    from lexrag.ingestion.embed import CachedEmbedder

                    embedder = CachedEmbedder(batch_size=cfg.get("embed_batch_size", 64))
                # parents are context-only; they are never searched, so they are not embedded
                vecs = embedder.embed([c.embed_text for c in searchable])
                vectors = {c.key: v for c, v in zip(searchable, vecs, strict=True)}
            write_chunks(doc_id, version, chunks, vectors, rebuild=args.rebuild)
            print(f"{'':13s} indexed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
