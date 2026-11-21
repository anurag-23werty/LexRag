# LexRAG eval report

_Generated 2026-11-22 01:02 · test set v1. Scores are percentages; retrieval metrics are over answerable questions only._

## Retrieval (all)

| Pipeline | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | ms/query | n |
|---|---|---|---|---|---|---|---|
| baseline | 59.4 | 70.3 | 60.9 | 62.7 | 57.6 | 964 | 138 |
| step0_grounded | 59.4 | 70.3 | 60.9 | 62.7 | 57.6 | 28 | 138 |
| step1_structure | 71.0 | 79.7 | 67.4 | 74.3 | 66.5 | 26 | 138 |
| step2_hybrid | 71.0 | 83.3 | 72.1 | 75.2 | 68.8 | 45 | 138 |
| step3_rerank | 79.7 | 97.1 | 89.5 | 85.8 | 83.0 | 2053 | 138 |
| step4_contextual | 79.0 | 95.7 | 90.2 | 85.5 | 83.5 | 2527 | 138 |
| step5_parent_child | 79.7 | 94.9 | 87.3 | 86.0 | 82.5 | 724 | 138 |
| full | 79.7 | 94.9 | 87.7 | 86.5 | 82.7 | 735 | 138 |
| side_dense_only | 71.0 | 79.7 | 67.4 | 74.3 | 66.5 | 28 | 138 |
| side_sparse_only | 67.4 | 77.5 | 67.4 | 71.2 | 65.1 | 43 | 138 |

**Recall@5 by question type**

| Pipeline | comparison | conversational | factual | multi_hop | unanswerable |
|---|---|---|---|---|---|
| baseline | 59.5 | 66.7 | 68.6 | 36.5 | – |
| step0_grounded | 59.5 | 66.7 | 68.6 | 36.5 | – |
| step1_structure | 59.5 | 52.4 | 82.9 | 44.2 | – |
| step2_hybrid | 64.3 | 61.9 | 86.4 | 48.1 | – |
| step3_rerank | 92.9 | 95.2 | 97.1 | 61.5 | – |
| step4_contextual | 92.9 | 100.0 | 95.7 | 65.4 | – |
| step5_parent_child | 85.7 | 100.0 | 95.7 | 55.8 | – |
| full | 85.7 | 100.0 | 95.7 | 57.7 | – |
| side_dense_only | 59.5 | 52.4 | 82.9 | 44.2 | – |
| side_sparse_only | 64.3 | 76.2 | 72.9 | 48.1 | – |

## End to end (all) · judge: qwen/qwen3.8-27b@j1

| Pipeline | Answer/refuse correct | False refusal | Missed refusal | Faithfulness | Correctness | Citation support | Cited gold provision | Grounded | Recall@5 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| step0_grounded | 100.0 | 0.0 | 0.0 | 100.0 | 66.7 | – | 66.7 | 100.0 | 50.0 | 3 |

**Correctness by question type**

| Pipeline | factual |
|---|---|
| step0_grounded | 66.7 |

## End to end (dev) · judge: qwen/qwen3.8-27b@j1

| Pipeline | Answer/refuse correct | False refusal | Missed refusal | Faithfulness | Correctness | Citation support | Cited gold provision | Grounded | Recall@5 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 83.9 | 16.1 | 0.0 | 84.6 | 70.2 | – | 0.0 | 0.0 | 57.7 | 31 |
| step0_grounded | 83.9 | 16.1 | 0.0 | 92.9 | 67.9 | 100.0 | 81.0 | 95.2 | 57.7 | 31 |
| step3_rerank | 87.1 | 12.9 | 0.0 | 90.9 | 76.1 | – | 100.0 | 95.5 | 86.5 | 31 |
| full | 93.5 | 6.5 | 0.0 | 89.2 | 79.2 | 100.0 | 100.0 | 83.3 | 86.5 | 31 |

**Correctness by question type**

| Pipeline | comparison | conversational | factual | multi_hop | unanswerable |
|---|---|---|---|---|---|
| baseline | 62.5 | 50.0 | 79.5 | 75.0 | – |
| step0_grounded | 75.0 | 41.7 | 75.0 | 58.3 | – |
| step3_rerank | 75.0 | 56.2 | 87.5 | 58.3 | – |
| full | 81.2 | 50.0 | 88.5 | 75.0 | – |

