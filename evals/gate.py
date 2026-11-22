"""CI regression gate: retrieval metrics on the dev split must stay above evals/gate.yaml floors.

  uv run python -m evals.gate            # exit 1 if any metric is below its floor

Writes nothing to eval_runs (safe to run on every PR against the production database).
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import yaml

from evals.metrics.retrieval import retrieval_metrics
from evals.testset import fetch_db

CONFIG = Path(__file__).parent / "gate.yaml"


def main() -> int:
    from lexrag.retrieval.pipeline import load_pipeline

    cfg = yaml.safe_load(CONFIG.read_text())
    items = [it for _, it in fetch_db(cfg.get("version", "v1"), cfg["split"]) if it.qtype != "unanswerable"]
    if not items:
        print("gate: no test items in the database (run: python -m evals.testset load)")
        return 1
    retriever = load_pipeline(cfg["pipeline"])
    scores: dict[str, list[float]] = {k: [] for k in cfg["min"]}
    for it in items:
        ranked = [set(c.refs) for c in retriever.retrieve(it.retrieval_question)]
        m = retrieval_metrics(ranked, set(it.relevant_refs))
        for k, values in scores.items():
            values.append(m[k])
    failed = False
    print(f"gate · {cfg['pipeline']} · {cfg['split']} split · {len(items)} answerable questions")
    for k, floor in cfg["min"].items():
        v = statistics.fmean(scores[k])
        ok = v >= floor
        failed |= not ok
        print(f"  {k:10s} {v:.3f}  (floor {floor:.3f})  {'ok' if ok else 'FAIL'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
