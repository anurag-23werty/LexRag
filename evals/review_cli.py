"""Review synthetic test items: accept / edit / reject. Accepted items become source='synthetic_reviewed'.

  uv run python -m evals.review_cli            # pending items only
  uv run python -m evals.review_cli --all      # revisit everything

Keys: [a]ccept  [e]dit  [r]eject  [s]kip  [q]uit. Progress is saved after every decision.
"""
from __future__ import annotations

import argparse
import textwrap

from evals.testset import TESTSET_DIR, read_jsonl, write_jsonl
from lexrag.ingestion.corpus import CORPUS_DIR
from lexrag.ingestion.structure import ACTS, parse_statute

PATH = TESTSET_DIR / "synthetic.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    items = read_jsonl(PATH)
    todo = [i for i in items if args.all or i.get("status", "pending") == "pending"]
    if not todo:
        print("Nothing to review.")
        return
    provisions = {p.ref: p for a in ACTS for p in parse_statute(CORPUS_DIR / f"{a}.pdf", a)}
    print(f"{len(todo)} item(s) to review. For each: is the question natural, answered by the listed provisions "
          f"(or truly unanswerable), and is the reference answer correct?\n")

    for n, item in enumerate(todo, 1):
        print("=" * 100)
        print(f"[{n}/{len(todo)}] {item['qid']}  ({item['qtype']})  status={item.get('status', 'pending')}")
        for turn in item.get("chat_history", []):
            print(f"  {turn['role']:>9}: {turn['content']}")
        print(f"\n  QUESTION: {item['question']}")
        if item.get("standalone_question"):
            print(f"  STANDALONE: {item['standalone_question']}")
        print(f"  REFERENCE: {item.get('reference_answer')}")
        for ref in item.get("relevant_refs", []):
            p = provisions.get(ref)
            if p:
                print(f"\n  --- {p.label}: {p.title}")
                print(textwrap.indent(textwrap.fill(p.text[:1500], 96), "  "))
        while True:
            choice = input("\n  [a]ccept [e]dit [r]eject [s]kip [q]uit > ").strip().lower()
            if choice in ("a", "e", "r", "s", "q"):
                break
        if choice == "q":
            break
        if choice == "s":
            continue
        if choice == "e":
            q = input("  new question (enter = keep): ").strip()
            ref = input("  new reference answer (enter = keep): ").strip()
            item["question"] = q or item["question"]
            item["reference_answer"] = ref or item.get("reference_answer")
            choice = "a"
        if choice == "a":
            item["status"], item["source"] = "accepted", "synthetic_reviewed"
        else:
            item["status"] = "rejected"
        write_jsonl(PATH, items)

    done = sum(i.get("status") in ("accepted", "rejected") for i in items)
    print(f"\nReviewed {done}/{len(items)}. Reload: uv run python -m evals.testset load")


if __name__ == "__main__":
    main()
