# Engineering findings

Notes from building and testing LexRAG before the switch to Cohere reranking.

- **Reranker memory and accuracy.** The int8 ONNX reranker quantizes activations over the whole batch, so a
  passage's score depended on its batch-mates, and one 30-passage batch peaked at ~400 MiB. Scoring one passage
  per run cut the container peak from 505 to 309 MiB (it now fits a 512 MB free tier), with equal or better
  recall and about 2× faster reranking.
- **Where the latency really goes.** Per-stage timings showed retrieval takes ~1 s locally (rerank 0.4 s) while
  generation's median is 0.9 s but its tail reaches 55 s: free-tier per-minute token limits and retries after
  failed structured output. Reranking 20 candidates instead of 30 cut rerank time 29% *and* raised recall@5
  (88.4 → 90.2): fewer, better candidates give the cross-encoder fewer chances to promote a wrong one. A smaller
  reranker (TinyBERT) was measured and rejected (recall@5 81.5). Repeated first-turn questions are now served from
  a cache, and the embedding tokenizer is baked into the image so cold starts don't download it.
- **Graceful degradation.** When the embedding API failed (HTTP 402), every question failed. Now hybrid retrieval
  falls back to keyword search + reranking and marks the answer as degraded; permanent HTTP errors fail in 0.5 s
  instead of ~90 s of retries; evals keep the fallback off so an outage can't silently lower the numbers.
- **Silent eval corruption.** Provider rate-limit errors were being caught as "bad output" and turned into
  "not covered" refusals, which made one pipeline look like it refused 84% of questions. Rate limits now abort
  the eval run (and show a "try again" message in the app) instead of being recorded as answers.
- **Real quotes, unquoted sentences.** Checking every quote says nothing about a sentence that has none: 45% of tested
  answers had at least one. Most did restate a source, so flagging them all would have been noise. Matching words, numbers
  and "not" against the sources gave most of them a word-for-word quote, and 15% of answers still carry a warning.
- **Extra context can hurt.** Putting every section named in a question first dropped "first result right" from 90.6 to
  88.4, because sections are often named in passing. Adding them second, with table entries on top of the usual six
  sections, brought it back to 90.6 with recall unchanged.
- **A test can favour the thing it tests.** The multi-hop questions were generated from sections that cite each other, so a graph
  of citations was bound to do well on them (80.8 to 88.5). A second set of 30 everyday questions, written before looking at
  the graph, showed a much smaller gain (91.7 to 93.3).
- **Finding a section is not the same as sending it.** The graph found the right section on settling cases, and the
  12,000-character limit then cut it. Reading a few answers showed this; the search scores did not.
- **Tables contradict text.** The First Schedule's punishment column gives only the repeat-offence range for theft, and its
  own notes say it does not set the punishment. That column is not indexed.
