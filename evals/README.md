# LexRAG eval lab

## Test set

| File | Written by | Trust |
|---|---|---|
| `testset/golden.jsonl` | you (human) | highest — the dev split prefers these |
| `testset/seed.jsonl` | hand-picked, refs verified against the corpus | high |
| `testset/synthetic.jsonl` | LLM, from corpus provisions (`build_synthetic.py`) | low until reviewed (`review_cli.py`) |
| `testset/heldout.jsonl` | written after every setting was chosen; refs checked against the act text | scored once per pipeline |
| `testset/nli_sentences.jsonl` | 129 answer sentences with the sections they cite, labelled supported or not | tests the NLI check |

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
uv run python -m evals.judges.calibrate label --n 30      # label 30 answers yourself (cited sections shown)
uv run python -m evals.judges.calibrate report            # Cohen's κ: you vs the judge, and you vs the NLI check
uv run python -m evals.nli_check                          # NLI check on the 129 labelled sentences, about 15 s
uv run python -m evals.attacks                            # 8 prompt-injection attacks on the real model
```

### The held-out set

`heldout.jsonl` has 40 questions written after every pipeline setting was chosen. It is its own test set version
(`holdout1`) so it can't change the dev split, and it is locked by a hash (`heldout.lock`).

```bash
uv run python -m evals.testset lock            # once, before the first score
uv run python -m evals.testset load-heldout
uv run python -m evals.run --mode retrieval --version holdout1 --final --pipelines production
```

The runner refuses the set without `--final`, refuses it if the file changed after the lock, and refuses a second
finished run of the same pipeline and mode. A full run stopped by `--max-new` is unfinished and may be continued.
Questions it gets wrong are recorded, not fixed: a fix has to be measured on new questions.

Retrieval mode runs query transforms (planner, multi-query, HyDE) but not CRAG; CRAG changes what the generator
sees, so it is measured end to end (`crag_refused`, `crag_retried` are reported per question).

Full runs also score every cited sentence with the NLI check (`nli_any`: answers with at least one flagged sentence).
It needs no API, so cached answers can be re-scored for free.

Answers, judge verdicts and query transforms are cached in Postgres (`llm_cache`), keyed by everything that affects them.
Re-runs only pay for what changed.
