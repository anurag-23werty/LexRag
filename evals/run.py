"""Eval runner: pipelines × test set → eval_runs / eval_results in Postgres.

  # retrieval only — no LLM, every pipeline, every question, seconds:
  uv run python -m evals.run --mode retrieval
  # end to end with the judge — dev split, key pipelines (free-tier friendly; answers + verdicts cached):
  uv run python -m evals.run --mode full --split dev --pipelines baseline,step0_grounded,step3_rerank,full
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from collections import defaultdict

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text

from evals import cache
from evals.judges.judge import JUDGE_VERSION, Judge, scores_from_verdict
from evals.metrics.generation import citation_metrics, refusal_metrics
from evals.metrics.retrieval import retrieval_metrics
from evals.testset import HELDOUT_VERSION, TestItem, check_heldout_lock, fetch_db
from lexrag.db.session import get_engine
from lexrag.generation import nli
from lexrag.prompts.prompt_library import PROMPT_REGISTRY
from lexrag.retrieval.pipeline import list_pipelines, load_config_dict, load_pipeline
from lexrag.utils.config_loader import load_config

LADDER = ["baseline", "step0_grounded", "step1_structure", "step2_hybrid", "step3_rerank", "step4_contextual",
          "step5_parent_child", "step6_reorder", "step7_multi_query", "step8_decompose", "step9_router",
          "step10_crag", "full"]
FULL_DEFAULT = ["baseline", "step0_grounded", "step3_rerank", "step6_reorder", "step7_multi_query",
                "step8_decompose", "step10_crag"]
QUERY_PROMPTS = ["query_plan", "multi_query", "hyde", "crag_grade", "crag_rewrite", "chitchat"]


def uses_query_side(config: dict) -> bool:
    return any(config.get(k) for k in ("query", "router", "crag"))


def active_llm_settings() -> dict:
    """Part of the answer cache key: answers from different providers must not mix in one comparison."""
    from lexrag.utils.model_loader import ModelLoader

    loader = ModelLoader()
    provider = loader.api_key_mgr.default_llm_provider()
    return {provider: loader.config["llm"][provider]}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def history_messages(item: TestItem):
    return [HumanMessage(t.content) if t.role == "user" else AIMessage(t.content) for t in item.chat_history]


def summarise(rows: list[dict]) -> dict:
    """Mean of every metric over the items that have it, overall and per question type."""
    def mean_of(subset):
        acc: dict[str, list[float]] = defaultdict(list)
        for r in subset:
            for k, v in r["metrics"].items():
                if isinstance(v, (int, float)):
                    acc[k].append(float(v))
        return {k: round(statistics.fmean(v), 4) for k, v in acc.items()} | {
            "n": len(subset), "n_answerable": sum(r["qtype"] != "unanswerable" for r in subset)}

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["qtype"]].append(r)
    return {"overall": mean_of(rows), "by_qtype": {t: mean_of(v) for t, v in sorted(by_type.items())}}


class BudgetReached(Exception):
    """--max-new answers generated. Everything so far is cached, so the next run continues from here."""


class Runner:
    def __init__(self, mode: str, split: str | None, version: str, judge_model: str | None, max_new: int = 0):
        self.max_new, self.new_answers = max_new, 0
        self.mode, self.split, self.version = mode, split, version
        self.judge = Judge(judge_model) if (mode == "full" and judge_model) else None
        self.llm_settings = active_llm_settings() if mode == "full" else {}
        self.embedder = None

    # --- one pipeline ------------------------------------------------------------------------------------
    def run_pipeline(self, name: str, items: list[tuple[int, TestItem]]) -> dict:
        config = load_config_dict(name)
        with get_engine().begin() as conn:
            run_id = conn.execute(text("""
                INSERT INTO eval_runs (pipeline, config, testset_version, git_sha, judge_model, mode, split)
                VALUES (:p, CAST(:c AS jsonb), :v, :g, :j, :m, :s) RETURNING id"""),
                {"p": name, "c": json.dumps(config), "v": self.version, "g": git_sha(),
                 "j": (self.judge.model + "@" + JUDGE_VERSION) if self.judge else None,
                 "m": self.mode, "s": self.split or "all"}).scalar_one()

        retriever = load_pipeline(name, embedder=self.embedder)
        retriever.allow_sparse_fallback = False      # an embedding outage must abort the run, not degrade it
        self.embedder = retriever.embedder
        engine = None
        if self.mode == "retrieval" and uses_query_side(config):
            from lexrag.query.engine import QueryEngine

            engine = QueryEngine(retriever, strict=True)
        service = None
        if self.mode == "full":
            from lexrag.generation.service import RAGService

            service = RAGService(retriever, max_retries=10)   # ride out per-minute limits (honours retry-after)
            service.engine.strict = True   # a failed transform/grade aborts the run instead of skewing it

        rows = []
        for n, (tid, item) in enumerate(items, 1):
            t0 = time.perf_counter()
            row = self.evaluate(name, config, engine or retriever, service, item)
            row["latency"] = time.perf_counter() - t0
            rows.append(row)
            self.store(run_id, tid, row)
            if self.mode == "full":
                m = row["metrics"]
                print(f"  [{n}/{len(items)}] {item.qid:12s} decision={m.get('correct_decision', '-')} "
                      f"faith={m.get('faithfulness', '-')} correct={m.get('correctness', '-')}", flush=True)

        summary = summarise(rows)
        with get_engine().begin() as conn:
            conn.execute(text("UPDATE eval_runs SET finished_at = now(), summary = CAST(:s AS jsonb) WHERE id = :id"),
                         {"s": json.dumps(summary), "id": run_id})
        return {"run_id": run_id, **summary}

    # --- one question --------------------------------------------------------------------------------------
    def evaluate(self, name: str, config: dict, retriever, service, item: TestItem) -> dict:
        gold = set(item.relevant_refs)
        answerable = item.qtype != "unanswerable"
        metrics: dict[str, float] = {}
        answer = None

        if self.mode == "retrieval":
            if hasattr(retriever, "plan"):                       # QueryEngine: transforms + retrieval, no CRAG
                chunks = retriever.retrieve(retriever.plan(item.retrieval_question))
                metrics["llm_calls"] = retriever.stats.calls
            else:
                chunks = retriever.retrieve(item.retrieval_question)
            ranked = [{"id": c.id, "refs": c.refs} for c in chunks]
            metrics["retrieval_ms"] = sum(retriever.last_timings.values()) * 1000
        else:
            cached = self.cached_answer(config, service, item)
            ranked, answer = cached["ranked"], cached["answer"]
            trace = cached.get("trace") or {}
            metrics["crag_refused"] = float(trace.get("refused_by") == "crag")
            metrics["crag_retried"] = float(trace.get("attempts", 1) > 1)
            metrics.update({"total_s": cached["timings"].get("total", 0.0),
                            "tokens_in": cached["tokens"]["in"], "tokens_out": cached["tokens"]["out"]})
            metrics.update(refusal_metrics(answer["answerable"], answerable))
            if answerable and answer["answerable"]:
                metrics.update(citation_metrics(answer, gold))
            if answer["answerable"] and answer.get("citations"):
                # no LLM: an NLI model reads each cited sentence against its sections (lexrag/generation/nli.py)
                metrics.update(nli.metrics(answer["answer"], [c["content"] for c in cached["context"]]))
            if self.judge and answer["answerable"]:
                verdict = self.judge.judge(item.question, item.reference_answer,
                                           [c["content"] for c in cached["context"]], answer["answer"],
                                           answer.get("citations") or [])
                metrics.update(scores_from_verdict(verdict, item.reference_answer is not None))
                answer["judge"] = verdict

        if answerable:
            metrics.update(retrieval_metrics([set(r["refs"]) for r in ranked], gold))
        return {"qtype": item.qtype, "qid": item.qid, "ranked": ranked, "answer": answer, "metrics": metrics}

    def cached_answer(self, config: dict, service, item: TestItem) -> dict:
        parts = ["answer", config, self.llm_settings, PROMPT_REGISTRY["grounded_qa"].pretty_repr(),
                 item.question, [t.model_dump() for t in item.chat_history]]
        if uses_query_side(config):     # only then: keeps Phase 4 cache keys valid
            parts += [[PROMPT_REGISTRY[p].pretty_repr() for p in QUERY_PROMPTS], load_config().get("query_llm")]
        # answers made from another index (another embedding model) must not be reused; v1 keeps its old keys
        if (version := service.retriever.config.chunking.version) != "v1":
            parts.append(["index", version])
        key = cache.make_key(*parts)
        if (hit := cache.get(key)) is not None:
            return hit
        if self.max_new and self.new_answers >= self.max_new:
            raise BudgetReached
        self.new_answers += 1
        r = service.answer(item.question, history_messages(item) or None)
        value = {
            "answer": r.answer.model_dump(),
            "ranked": [{"id": c.id, "refs": c.refs} for c in r.ranked],
            "context": [{"id": c.id, "refs": c.refs, "content": c.content} for c in r.chunks],
            "retrieval_query": r.retrieval_query, "timings": r.timings,
            "tokens": {"in": r.generation.input_tokens + r.query_stats.input_tokens,
                       "out": r.generation.output_tokens + r.query_stats.output_tokens},
            "trace": r.trace,
        }
        cache.put(key, "answer", value)
        return value

    def store(self, run_id: int, testset_id: int, row: dict) -> None:
        with get_engine().begin() as conn:
            conn.execute(text("""
                INSERT INTO eval_results (run_id, testset_id, retrieved_refs, answer, metrics, latency_ms)
                VALUES (:r, :t, :refs, CAST(:a AS jsonb), CAST(:m AS jsonb), :lat)
                ON CONFLICT (run_id, testset_id) DO UPDATE SET answer = EXCLUDED.answer, metrics = EXCLUDED.metrics"""),
                {"r": run_id, "t": testset_id, "refs": [";".join(x["refs"]) for x in row["ranked"]],
                 "a": json.dumps(row["answer"]), "m": json.dumps(row["metrics"]), "lat": int(row["latency"] * 1000)})


def guard_heldout(names: list[str], mode: str, final: bool) -> None:
    """The held-out questions are scored once per pipeline and mode, from a locked file, and only on purpose.
    A run stopped by --max-new is unfinished and may be continued."""
    check_heldout_lock()
    if not final:
        raise SystemExit(f"{HELDOUT_VERSION} is the held-out set: add --final to score it (once per pipeline).")
    with get_engine().connect() as conn:
        done = {r.pipeline for r in conn.execute(text("""
            SELECT pipeline FROM eval_runs WHERE testset_version = :v AND mode = :m AND finished_at IS NOT NULL"""),
            {"v": HELDOUT_VERSION, "m": mode})}
    if again := sorted(set(names) & done):
        raise SystemExit(f"already scored on the held-out set ({mode}): {', '.join(again)}. "
                         "Report that result; scoring again until it looks better would make the set tuned, not held out.")


def main() -> None:
    eval_cfg = load_config().get("eval", {})
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    ap.add_argument("--pipelines", default=None, help="comma-separated; default: ladder (retrieval) / key 4 (full)")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--version", default=eval_cfg.get("testset_version", "v1"))
    ap.add_argument("--judge-model", default=eval_cfg.get("judge_model", "qwen/qwen3.8-27b"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--final", action="store_true",
                    help=f"required for the held-out set ({HELDOUT_VERSION}): you mean to report this result")
    ap.add_argument("--max-new", type=int, default=0,
                    help="stop (exit code 75) after this many uncached answers; for daily free-tier batches")
    args = ap.parse_args()

    if args.pipelines:
        names = args.pipelines.split(",")
    elif args.mode == "retrieval":
        names = [p for p in LADDER if p in list_pipelines()] + [p for p in list_pipelines() if p.startswith("side_")]
    else:
        names = FULL_DEFAULT
    split = None if args.split == "all" else args.split
    items = fetch_db(args.version, split)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("no test items — run: uv run python -m evals.testset load")

    if args.version == HELDOUT_VERSION:
        guard_heldout(names, args.mode, args.final)
    runner = Runner(args.mode, split, args.version, None if args.no_judge else args.judge_model,
                    args.max_new)
    print(f"{args.mode} eval · {len(items)} questions · split={args.split} · {len(names)} pipelines")
    for name in names:
        t = time.time()
        print(f"\n▶ {name}", flush=True)
        try:
            res = runner.run_pipeline(name, items)
        except BudgetReached:
            print(f"  stopped after {runner.new_answers} new answers (--max-new); run again to continue")
            raise SystemExit(75) from None
        o = res["overall"]
        keys = ["hit@1", "hit@5", "recall@5", "mrr", "ndcg@5"] + (
            ["correct_decision", "faithfulness", "correctness", "citation_support", "cited_gold"]
            if args.mode == "full" else [])
        print(f"  run {res['run_id']}: " + "  ".join(f"{k}={o[k]:.3f}" for k in keys if k in o)
              + f"  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
