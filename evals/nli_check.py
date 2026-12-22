"""How well does the NLI check (lexrag/generation/nli.py) tell supported sentences from unsupported ones?

    uv run python -m evals.nli_check

evals/testset/nli_sentences.jsonl holds 129 sentences from LexRAG's answers, each with the sections it cites:
65 supported, 13 real mistakes labelled by hand, and 51 supported sentences with one number or legal term changed.
The labels were written by the developer with an AI assistant, not by a lawyer.

The threshold is also tested the honest way: chosen on one half of the sentences (false alarms at most 5%) and scored
on the other half, over 10 random splits. A sentence and its changed copy always stay on the same side.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from lexrag.generation import nli

DATA = Path(__file__).parent / "testset" / "nli_sentences.jsonl"
THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def load() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("//")]


def score(items: list[dict]) -> None:
    """The same decision as the live check (nli.judge), with the entailment score kept so thresholds can be compared."""
    for e in items:
        flag = nli.judge(e["hypothesis"], e["premises"], threshold=1.01)      # 1.01: never None unless verbatim
        e["rule"] = flag is not None and flag.reason == "number"
        e["nli"] = 1.0 if flag is None else (flag.score if flag.reason == "nli" else 0.0)


def counts(items: list[dict], th: float) -> dict:
    flagged = [e["rule"] or e["nli"] < th for e in items]
    wrong = [e["label"] == "unsupported" for e in items]
    by_kind: dict[str, list[int]] = {}
    for f, e in zip(flagged, items, strict=True):
        if e["label"] == "unsupported":
            by_kind.setdefault(e["kind"], [0, 0])
            by_kind[e["kind"]][0] += f
            by_kind[e["kind"]][1] += 1
    return {"caught": sum(f and w for f, w in zip(flagged, wrong, strict=True)), "wrong": sum(wrong),
            "false_alarms": sum(f and not w for f, w in zip(flagged, wrong, strict=True)), "right": len(items) - sum(wrong),
            "by_kind": by_kind}


def held_out(items: list[dict], splits: int = 10) -> tuple[float, float]:
    base = lambda e: e["id"].split("-", 1)[1]
    ids = sorted({base(e) for e in items})
    tot = [0, 0, 0, 0]
    for seed in range(splits):
        random.Random(seed).shuffle(ids)
        half = set(ids[: len(ids) // 2])
        a, b = [e for e in items if base(e) in half], [e for e in items if base(e) not in half]
        for train, test in ((a, b), (b, a)):
            ok = [t for t in THRESHOLDS if counts(train, t)["false_alarms"] <= 0.05 * counts(train, t)["right"]] or [THRESHOLDS[0]]
            c = counts(test, max(ok, key=lambda t: counts(train, t)["caught"]))
            tot = [x + y for x, y in zip(tot, (c["caught"], c["wrong"], c["false_alarms"], c["right"]), strict=True)]
    return tot[0] / tot[1], tot[2] / tot[3]


def main() -> None:
    items = load()
    t = time.perf_counter()
    score(items)
    print(f"{len(items)} sentences scored in {time.perf_counter() - t:.0f} s\n")
    rule = sum(e["rule"] and e["label"] == "unsupported" for e in items), sum(e["rule"] and e["label"] == "supported" for e in items)
    print(f"number and term rule alone: catches {rule[0]}, false alarms {rule[1]}")
    for th in THRESHOLDS:
        c = counts(items, th)
        kinds = ", ".join(f"{k} {a}/{n}" for k, (a, n) in c["by_kind"].items())
        mark = "  ← used" if th == nli.THRESHOLD else ""
        print(f"rule or entailment < {th:<4}: catches {c['caught']}/{c['wrong']} ({kinds}), "
              f"false alarms {c['false_alarms']}/{c['right']}{mark}")
    caught, false_alarms = held_out(items)
    print(f"\nthreshold chosen on one half, scored on the other (10 splits): catches {caught:.0%} of unsupported "
          f"sentences, false alarms on {false_alarms:.1%} of supported ones")


if __name__ == "__main__":
    main()
