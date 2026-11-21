"""Judge calibration (ARCHITECTURE.md §11.3): is the LLM judge trustworthy?

1. `label`  — you label judged answers yourself (faithful? correct?) in the terminal.
2. `report` — agreement between your labels and the judge: Cohen's κ and a confusion matrix per metric.
   Rule of thumb: κ ≥ 0.6 → trust the judge for that metric; lower → fix the judge prompt/model and re-run.

  uv run python -m evals.judges.calibrate label --n 30
  uv run python -m evals.judges.calibrate report

Binarisation: judge faithful = all claims supported (faithfulness == 1.0); judge correct = correctness ≥ 4/5.
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

from sqlalchemy import text

from lexrag.db.session import get_engine

LABELS = Path(__file__).parent / "human_labels.jsonl"


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """κ = (p_o − p_e) / (1 − p_e): agreement corrected for chance."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def judged_results() -> list[dict]:
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT r.id AS result_id, t.qid, t.question, t.reference_answer, r.answer, r.metrics, e.pipeline
            FROM eval_results r JOIN eval_runs e ON e.id = r.run_id JOIN testset t ON t.id = r.testset_id
            WHERE e.mode = 'full' AND r.answer ? 'judge'""")).mappings().all()
    return [dict(r) for r in rows]


def load_labels() -> dict[int, dict]:
    if not LABELS.exists():
        return {}
    return {(d := json.loads(line))["result_id"]: d for line in LABELS.read_text().splitlines() if line.strip()}


def label(n: int, seed: int) -> None:
    labels = load_labels()
    pool = [r for r in judged_results() if r["result_id"] not in labels]
    random.Random(seed).shuffle(pool)
    print(f"{len(labels)} labelled so far; labelling up to {n} more. Judge verdicts are hidden until you answer.\n")
    for i, r in enumerate(pool[:n], 1):
        a = r["answer"]
        print("=" * 100)
        print(f"[{i}/{min(n, len(pool))}] {r['qid']} via {r['pipeline']}")
        print(f"Q: {r['question']}\nREFERENCE: {r['reference_answer']}\n")
        print(textwrap.fill("ANSWER: " + a["answer"], 100))
        for c in a.get("citations") or []:
            print(f'  [{c["marker"]}] {c["reference"]}: "{textwrap.shorten(c["quote"], 110)}"')
        faithful = input("\nEvery claim supported by the cited/retrieved law? [y/n/q] ").strip().lower()
        if faithful == "q":
            break
        correct = input("Correct and complete vs the reference? [y/n] ").strip().lower()
        with LABELS.open("a") as f:
            f.write(json.dumps({"result_id": r["result_id"], "faithful": faithful == "y",
                                "correct": correct == "y"}) + "\n")
        j = a["judge"]
        print(f"  (judge: faithfulness={r['metrics'].get('faithfulness')} correctness={j['correctness']}/5 — "
              f"{j.get('rationale', '')})")


def report() -> dict:
    labels = load_labels()
    results = {r["result_id"]: r for r in judged_results()}
    pairs = [(labels[k], results[k]) for k in labels if k in results]
    out = {}
    for metric, judge_pass in (("faithful", lambda m, j: m.get("faithfulness", 1.0) >= 1.0),
                               ("correct", lambda m, j: j["correctness"] >= 4)):
        human = [h[metric] for h, _ in pairs]
        judge = [judge_pass(r["metrics"], r["answer"]["judge"]) for _, r in pairs]
        k = cohen_kappa(human, judge)
        cm = {f"human_{h}_judge_{j}": sum(1 for x, y in zip(human, judge, strict=True) if x == h and y == j)
              for h in (True, False) for j in (True, False)}
        out[metric] = {"kappa": round(k, 3), "n": len(pairs), "agreement": round(
            sum(x == y for x, y in zip(human, judge, strict=True)) / len(pairs), 3) if pairs else None, **cm}
        verdict = "trust" if k >= 0.6 else "do NOT trust yet"
        print(f"{metric:9s} κ={k:.3f}  n={len(pairs)}  → {verdict}   {cm}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "report"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    label(args.n, args.seed) if args.cmd == "label" else report()


if __name__ == "__main__":
    main()
