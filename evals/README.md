# LexRAG eval lab

## Test set

| File | Written by | Trust |
|---|---|---|
| `testset/golden.jsonl` | you (human) | highest — the dev split prefers these |
| `testset/seed.jsonl` | hand-picked, refs verified against the corpus | high |
| `testset/synthetic.jsonl` | LLM, from corpus provisions (`build_synthetic.py`) | low until reviewed (`review_cli.py`) |

Every item: `qid`, `qtype` (factual · multi_hop · comparison · unanswerable · conversational), `question`,
`reference_answer` (null for unanswerable), `relevant_refs` (citation keys from `testset/refs_catalog.csv`;
empty for unanswerable). Conversational items add `chat_history` and a `standalone_question`.

### Writing golden questions (≈60, about 2 hours)

1. Write questions **a law student or UPSC aspirant would actually ask**, in their words. Don't copy
   statute wording into the question; that makes retrieval artificially easy.
2. Look up the provisions that answer it (`refs_catalog.csv`, or `scripts/retrieve.py "<question>"`) and
   **read them**. List every provision needed in `relevant_refs`.
3. Write a 1–3 sentence `reference_answer` from the statute text, not from memory.
4. Unanswerable questions should be **near misses**: about Indian law, plausible, but not answered by these
   four acts (tax rates, state rules, specific court judgments, the old IPC numbering, fines the act doesn't state).
5. Validate: `uv run python -m evals.testset stats`

## Running

```bash
uv run python -m evals.testset load                       # validate + assign dev/test split + upsert
uv run python -m evals.run --mode retrieval               # all pipelines × all questions (LLM only for query transforms, cached)
uv run python -m evals.run --mode full --split dev --pipelines baseline,step0_grounded,step3_rerank,step10_crag
uv run python -m evals.report                             # markdown tables → evals/results/latest.md
uv run python -m evals.judges.calibrate                   # label 30 answers, get Cohen's κ for the judge
```

Retrieval mode runs query transforms (planner, multi-query, HyDE) but not CRAG; CRAG changes what the generator
sees, so it is measured end to end (`crag_refused`, `crag_retried` are reported per question).

Answers, judge verdicts and query transforms are cached in Postgres (`llm_cache`), keyed by everything that affects them.
Re-runs only pay for what changed.
