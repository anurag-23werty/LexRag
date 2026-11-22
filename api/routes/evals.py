"""Eval Lab data: runs, per-question results, the ablation ladder, judge calibration."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text

from lexrag.db.session import get_engine

router = APIRouter(prefix="/eval")


def _overall(summary: dict | None) -> dict:
    return (summary or {}).get("overall", {})


@router.get("/runs")
def runs(mode: str | None = None, limit: int = Query(100, le=500)):
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT id, pipeline, mode, split, testset_version, git_sha, judge_model, finished_at, summary
            FROM eval_runs WHERE finished_at IS NOT NULL AND (CAST(:m AS text) IS NULL OR mode = :m)
            ORDER BY finished_at DESC LIMIT :n"""), {"m": mode, "n": limit}).mappings().all()
    return {"runs": [{**{k: v for k, v in r.items() if k != "summary"}, "overall": _overall(r["summary"])}
                     for r in rows]}


@router.get("/runs/{run_id}")
def run_detail(run_id: int):
    with get_engine().connect() as conn:
        run = conn.execute(text("SELECT id, pipeline, mode, split, config, summary, judge_model, finished_at "
                                "FROM eval_runs WHERE id = :id"), {"id": run_id}).mappings().first()
        if not run:
            raise HTTPException(404, "no such run")
        rows = conn.execute(text("""
            SELECT t.qid, t.qtype, t.question, t.reference_answer, t.relevant_refs, r.retrieved_refs, r.answer,
                   r.metrics, r.latency_ms
            FROM eval_results r JOIN testset t ON t.id = r.testset_id WHERE r.run_id = :id ORDER BY t.qid"""),
            {"id": run_id}).mappings().all()
    return {"run": dict(run), "results": [dict(r) for r in rows]}


@router.get("/compare")
def compare(runs: str):
    ids = [int(x) for x in runs.split(",") if x.strip().isdigit()][:20]
    with get_engine().connect() as conn:
        rows = conn.execute(text("SELECT id, pipeline, mode, split, summary FROM eval_runs WHERE id = ANY(:ids)"),
                            {"ids": ids}).mappings().all()
    return {"runs": [{"id": r["id"], "pipeline": r["pipeline"], "mode": r["mode"], "split": r["split"],
                      "overall": _overall(r["summary"]), "by_qtype": (r["summary"] or {}).get("by_qtype", {})}
                     for r in rows]}


@router.get("/ladder")
def ladder(mode: str = "retrieval", split: str | None = None, version: str = "v1"):
    """Latest finished run per pipeline, in ablation-ladder order."""
    from evals.report import latest_runs, order

    latest = latest_runs(mode, version)
    splits = sorted({s for _, s in latest})
    split = split or ("all" if "all" in splits else (splits[0] if splits else "all"))
    names = order(p for (p, s) in latest if s == split)
    return {"mode": mode, "split": split, "splits": splits, "rows": [
        {"pipeline": n, "run_id": latest[(n, split)]["id"], "description": latest[(n, split)]["config"].get("description"),
         "overall": _overall(latest[(n, split)]["summary"]),
         "by_qtype": latest[(n, split)]["summary"].get("by_qtype", {})} for n in names]}


@router.get("/calibration")
def calibration():
    """Judge vs human agreement (Cohen's κ per metric) from evals/judges/human_labels.jsonl."""
    from evals.judges.calibrate import LABELS, report

    if not LABELS.exists():
        return {"labels": 0, "metrics": {}, "note": "no human labels yet: python -m evals.judges.calibrate label"}
    return {"metrics": report()}
