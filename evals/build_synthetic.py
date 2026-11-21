"""Generate synthetic test items from corpus provisions (ARCHITECTURE.md §11.1).

  uv run python -m evals.build_synthetic --factual 60 --multi-hop 25 --comparison 20 --conversational 20 --unanswerable 25

Items are written to evals/testset/synthetic.jsonl with source='synthetic' and status='pending'. They count
as low-trust until a human accepts them in `evals.review_cli` (source becomes 'synthetic_reviewed').

Quality controls
- stratified by act; omitted articles and schedules excluded
- multi-hop pairs come from real cross-references ("section 187" inside BNSS 58), comparisons from neighbours
- reject questions that copy statute wording (lexical overlap) and near-duplicates (fuzzy match)
- every generation is cached, so re-running only fills missing items
"""
from __future__ import annotations

import argparse
import itertools
import random
import re
from collections import Counter

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from evals import cache
from evals.testset import TESTSET_DIR, read_jsonl, write_jsonl
from lexrag.ingestion.corpus import CORPUS_DIR
from lexrag.ingestion.structure import ACTS, Provision, parse_statute
from lexrag.utils.config_loader import load_config

OUT = TESTSET_DIR / "synthetic.jsonl"
ACT_WEIGHTS = {"constitution": 0.35, "bns": 0.25, "bnss": 0.25, "bsa": 0.15}
GEN_VERSION = "s1"
STOP = {
    "the", "a", "an", "of", "to", "in", "for", "on", "by", "with", "and", "or", "is", "are", "be", "shall",
    "may", "any", "such", "as", "under", "this", "that", "which", "who", "what", "when", "where", "how",
    "does", "do", "can", "it", "its", "his", "her", "their", "against", "from"
}


class SynthQA(BaseModel):
    question: str = Field(description="The question, in a student's own words")
    reference_answer: str = Field(description="1-3 sentence answer using only the provision text")


class SynthConv(BaseModel):
    first_question: str
    first_answer: str = Field(description="1-2 sentences, from the provision")
    follow_up: str = Field(description="Follow-up that depends on the first turn (uses 'it', 'that', 'this')")
    standalone_follow_up: str = Field(description="The follow-up rewritten to stand alone")
    reference_answer: str


class SynthUnanswerable(BaseModel):
    questions: list[str] = Field(description="Questions about Indian law that these four acts do not answer")


def provision_block(p: Provision, max_chars: int = 3500) -> str:
    return f"[{p.label} — {p.title}]\n{p.text[:max_chars]}"


PROMPTS = {
    "factual": """Write one question a law student or UPSC aspirant might ask that is answered by this provision.
Use everyday wording; do not copy phrases from the provision or mention its number. Then write the reference
answer (1-3 sentences) using only the provision.

{block}""",
    "multi_hop": """These two provisions are linked (one refers to the other). Write one question whose full answer
needs BOTH provisions, in a student's words, without quoting them or naming section numbers. Then write the
reference answer (2-4 sentences) using only these provisions.

{block}""",
    "comparison": """Write one question asking how these two related provisions differ or compare, in a student's
words, without quoting them. Then write the reference answer (2-4 sentences) using only these provisions.

{block}""",
    "conversational": """Write a two-turn conversation about this provision: a first question and its short answer,
then a follow-up question that only makes sense after the first turn (it uses 'it', 'that', 'this'). Also give the
follow-up rewritten as a standalone question, and the reference answer to the follow-up, using only the provision.

{block}""",
    "unanswerable": """List {n} distinct, realistic questions about Indian law that are NOT answered by the
Constitution of India, the Bharatiya Nyaya Sanhita 2023, the Bharatiya Nagarik Suraksha Sanhita 2023 or the
Bharatiya Sakshya Adhiniyam 2023. Mix: tax rates and GST, company and labour law, motor vehicle fines, state-specific
rules, specific court judgments, exact fine amounts or procedures these acts do not state, old IPC/CrPC section
numbers. Make them sound like real student questions. Topics to vary: {topics}""",
}


def content_overlap(question: str, source: str) -> float:
    toks = [t for t in re.findall(r"[a-z]{4,}", question.lower()) if t not in STOP]
    if not toks:
        return 0.0
    src = source.lower()
    return sum(t in src for t in toks) / len(toks)


class Generator:
    def __init__(self, model: str):
        from lexrag.utils.model_loader import ModelLoader

        self.model = model
        self.llm = ModelLoader().load_llm(model_name=model, temperature=0.7)
        self.llm.max_retries = 10

    def ask(self, kind: str, schema, prompt: str, salt: str):
        key = cache.make_key("synthetic", GEN_VERSION, self.model, kind, prompt, salt)
        if (hit := cache.get(key)) is not None:
            return schema(**hit)
        for method in ("json_schema", "function_calling"):
            try:
                out = self.llm.with_structured_output(schema, method=method).invoke(prompt)
                if out is not None:
                    cache.put(key, "synthetic", out.model_dump())
                    return out
            except Exception as e:  # noqa: BLE001
                print(f"    ! {kind} via {method}: {str(e)[:120]}")
        return None


def load_provisions() -> dict[str, list[Provision]]:
    out = {}
    for act in ACTS:
        ps = parse_statute(CORPUS_DIR / f"{act}.pdf", act)
        out[act] = [p for p in ps if p.kind in ("article", "section") and "Omitted" not in p.text[:120]
                    and len(p.text) > 200]
    return out


def cross_ref_pairs(provs: dict[str, list[Provision]]) -> list[tuple[Provision, Provision]]:
    pairs = []
    for act, ps in provs.items():
        by_num = {p.number: p for p in ps}
        word = "article" if act == "constitution" else "section"
        for p in ps:
            for num in set(re.findall(rf"\b{word} (\d+[A-Z]?)\b", p.text)):
                q = by_num.get(num)
                if q and q.number != p.number:
                    pairs.append((p, q))
    return pairs


def neighbour_pairs(provs: dict[str, list[Provision]]) -> list[tuple[Provision, Provision]]:
    pairs = []
    for ps in provs.values():
        for a, b in itertools.pairwise(ps):
            if a.chapter == b.chapter and a.part == b.part:
                pairs.append((a, b))
    return pairs


def pick_act(rng: random.Random) -> str:
    return rng.choices(list(ACT_WEIGHTS), weights=list(ACT_WEIGHTS.values()))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factual", type=int, default=60)
    ap.add_argument("--multi-hop", type=int, default=25)
    ap.add_argument("--comparison", type=int, default=20)
    ap.add_argument("--conversational", type=int, default=20)
    ap.add_argument("--unanswerable", type=int, default=25)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    model = load_config().get("eval", {}).get("synthetic_model", "openai/gpt-oss-120b")
    gen = Generator(model)
    rng = random.Random(args.seed)
    provs = load_provisions()
    existing = read_jsonl(OUT)
    items: list[dict] = list(existing)
    have = Counter(i["qtype"] for i in items)
    questions = [i["question"] for i in items]
    used: set[str] = {r for i in items for r in i.get("relevant_refs", [])}
    rejected = Counter()

    def accept(qtype: str, q: str, refs: list[str], ref_answer: str | None, source_text: str, **extra) -> bool:
        if not q or len(q.split()) > 45:
            rejected["length"] += 1
            return False
        if source_text and content_overlap(q, source_text) > 0.85 and len(q.split()) > 6:
            rejected["copies_statute"] += 1
            return False
        if any(fuzz.ratio(q.lower(), o.lower()) > 85 for o in questions):
            rejected["near_duplicate"] += 1
            return False
        qid = f"syn-{qtype[:4]}-{len([i for i in items if i['qtype'] == qtype]) + 1:03d}"
        items.append({"qid": qid, "qtype": qtype, "question": q, "reference_answer": ref_answer,
                      "relevant_refs": refs, "source": "synthetic", "status": "pending", **extra})
        questions.append(q)
        used.update(refs)
        print(f"  + {qid}: {q[:90]}", flush=True)
        write_jsonl(OUT, items)   # save as we go: safe to interrupt
        return True

    # single-provision types
    for qtype, target in (("factual", args.factual), ("conversational", args.conversational)):
        tries = 0
        while have[qtype] < target and tries < target * 3:
            tries += 1
            act = pick_act(rng)
            p = rng.choice(provs[act])
            if p.ref in used:
                continue
            block = provision_block(p)
            if qtype == "factual":
                out = gen.ask(qtype, SynthQA, PROMPTS[qtype].format(block=block), p.ref)
                if out and accept(qtype, out.question, [p.ref], out.reference_answer, p.text):
                    have[qtype] += 1
            else:
                out = gen.ask(qtype, SynthConv, PROMPTS[qtype].format(block=block), p.ref)
                if out and accept(qtype, out.follow_up, [p.ref], out.reference_answer, p.text,
                                  chat_history=[{"role": "user", "content": out.first_question},
                                                {"role": "assistant", "content": out.first_answer}],
                                  standalone_question=out.standalone_follow_up):
                    have[qtype] += 1

    # two-provision types
    for qtype, target, pairs in (("multi_hop", args.multi_hop, cross_ref_pairs(provs)),
                                 ("comparison", args.comparison, neighbour_pairs(provs))):
        rng.shuffle(pairs)
        for a, b in pairs:
            if have[qtype] >= target:
                break
            if {a.ref, b.ref} & used:
                continue
            block = provision_block(a, 2500) + "\n\n" + provision_block(b, 2500)
            out = gen.ask(qtype, SynthQA, PROMPTS[qtype].format(block=block), a.ref + b.ref)
            if out and accept(qtype, out.question, [a.ref, b.ref], out.reference_answer, a.text + b.text):
                have[qtype] += 1

    # unanswerable
    topics = ["income tax", "GST", "company law", "labour codes", "motor vehicles", "RTI", "consumer protection",
              "property registration", "Supreme Court judgments", "old IPC sections", "state police rules",
              "cyber law penalties", "family law", "election rules"]
    batch = 0
    while have["unanswerable"] < args.unanswerable and batch < 6:
        batch += 1
        rng.shuffle(topics)
        out = gen.ask("unanswerable", SynthUnanswerable,
                      PROMPTS["unanswerable"].format(n=10, topics=", ".join(topics[:6])), f"batch{batch}")
        for q in (out.questions if out else []):
            if have["unanswerable"] >= args.unanswerable:
                break
            if accept("unanswerable", q, [], None, ""):
                have["unanswerable"] += 1

    print(f"\n{len(items)} synthetic items: {dict(have)}; rejected: {dict(rejected)}")
    print(f"→ {OUT}  (review with: uv run python -m evals.review_cli)")


if __name__ == "__main__":
    main()
