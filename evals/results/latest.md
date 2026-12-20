# LexRAG eval report

_Generated 2026-12-20 23:44 · test set v1. Scores are percentages; retrieval metrics are over answerable questions only._

## Retrieval (all)

| Pipeline | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | ms/query | n |
|---|---|---|---|---|---|---|---|
| baseline | 59.4 | 70.3 | 60.9 | 62.7 | 57.6 | 964 | 138 |
| step0_grounded | 59.4 | 70.3 | 60.9 | 62.7 | 57.6 | 28 | 138 |
| step1_structure | 71.0 | 79.7 | 67.4 | 74.3 | 66.5 | 26 | 138 |
| step2_hybrid | 71.0 | 83.3 | 72.1 | 75.2 | 68.8 | 45 | 138 |
| step3_rerank | 79.7 | 97.1 | 89.9 | 86.0 | 83.3 | 1273 | 138 |
| step4_contextual | 76.8 | 95.7 | 89.5 | 84.1 | 81.9 | 1136 | 138 |
| step5_parent_child | 80.4 | 94.9 | 87.7 | 86.4 | 82.9 | 532 | 138 |
| step6_reorder | 80.4 | 95.7 | 88.4 | 86.9 | 83.3 | 481 | 138 |
| step7_multi_query | 79.7 | 94.9 | 88.4 | 86.1 | 83.2 | 646 | 138 |
| step8_decompose | 79.7 | 98.6 | 92.4 | 87.2 | 85.7 | 1047 | 138 |
| step9_router | 79.0 | 98.6 | 92.4 | 86.9 | 85.5 | 1113 | 138 |
| step10_crag | 79.0 | 98.6 | 92.4 | 86.9 | 85.5 | 1115 | 138 |
| full | 79.0 | 98.6 | 92.4 | 86.9 | 85.5 | 1039 | 138 |
| side_cohere_pro | 90.6 | 100.0 | 96.0 | 94.8 | 92.6 | 4828 | 138 |
| side_dense_only | 71.0 | 79.7 | 67.4 | 74.3 | 66.5 | 28 | 138 |
| side_rerank10 | 79.7 | 93.5 | 85.5 | 85.0 | 81.2 | 194 | 138 |
| side_rerank15 | 80.4 | 96.4 | 88.8 | 86.7 | 83.5 | 272 | 138 |
| side_rerank20 | 80.4 | 97.8 | 90.2 | 87.2 | 84.2 | 415 | 138 |
| side_sparse_only | 67.4 | 77.5 | 67.4 | 71.2 | 65.1 | 43 | 138 |
| side_tinybert | 62.3 | 89.9 | 81.5 | 73.3 | 72.0 | 933 | 138 |

**Recall@5 by question type**

| Pipeline | comparison | conversational | factual | multi_hop | unanswerable |
|---|---|---|---|---|---|
| baseline | 59.5 | 66.7 | 68.6 | 36.5 | – |
| step0_grounded | 59.5 | 66.7 | 68.6 | 36.5 | – |
| step1_structure | 59.5 | 52.4 | 82.9 | 44.2 | – |
| step2_hybrid | 64.3 | 61.9 | 86.4 | 48.1 | – |
| step3_rerank | 90.5 | 95.2 | 97.1 | 65.4 | – |
| step4_contextual | 90.5 | 100.0 | 95.7 | 63.5 | – |
| step5_parent_child | 85.7 | 100.0 | 95.7 | 57.7 | – |
| step6_reorder | 85.7 | 100.0 | 95.7 | 61.5 | – |
| step7_multi_query | 88.1 | 100.0 | 95.7 | 59.6 | – |
| step8_decompose | 97.6 | 100.0 | 97.1 | 69.2 | – |
| step9_router | 97.6 | 100.0 | 97.1 | 69.2 | – |
| step10_crag | 97.6 | 100.0 | 97.1 | 69.2 | – |
| full | 97.6 | 100.0 | 97.1 | 69.2 | – |
| side_cohere_pro | 97.6 | 100.0 | 99.3 | 82.7 | – |
| side_dense_only | 59.5 | 52.4 | 82.9 | 44.2 | – |
| side_rerank10 | 85.7 | 95.2 | 91.4 | 61.5 | – |
| side_rerank15 | 85.7 | 95.2 | 97.1 | 63.5 | – |
| side_rerank20 | 88.1 | 100.0 | 97.1 | 65.4 | – |
| side_sparse_only | 64.3 | 76.2 | 72.9 | 48.1 | – |
| side_tinybert | 85.7 | 85.7 | 87.1 | 59.6 | – |

## Retrieval (dev)

| Pipeline | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | ms/query | n |
|---|---|---|---|---|---|---|---|
| step6_reorder | 84.6 | 96.2 | 90.4 | 88.7 | 85.0 | 608 | 26 |
| side_cohere_fast | 92.3 | 96.2 | 90.4 | 94.2 | 89.7 | 4552 | 26 |
| side_cohere_pro | 96.2 | 100.0 | 96.2 | 98.1 | 95.0 | 5883 | 26 |
| side_rerank20 | 84.6 | 100.0 | 94.2 | 88.8 | 87.1 | 373 | 26 |

**Recall@5 by question type**

| Pipeline | comparison | conversational | factual | multi_hop | unanswerable |
|---|---|---|---|---|---|
| step6_reorder | 87.5 | 100.0 | 100.0 | 60.0 | – |
| side_cohere_fast | 87.5 | 75.0 | 96.2 | 90.0 | – |
| side_cohere_pro | 100.0 | 100.0 | 96.2 | 90.0 | – |
| side_rerank20 | 100.0 | 100.0 | 100.0 | 70.0 | – |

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
| step6_reorder | 96.8 | 3.2 | 0.0 | 92.5 | 76.0 | 100.0 | 100.0 | 88.0 | 90.4 | 31 |
| production | 96.8 | 3.2 | 0.0 | 88.4 | 73.0 | 100.0 | 96.0 | 84.0 | 94.2 | 31 |

**Correctness by question type**

| Pipeline | comparison | conversational | factual | multi_hop | unanswerable |
|---|---|---|---|---|---|
| baseline | 62.5 | 50.0 | 79.5 | 75.0 | – |
| step0_grounded | 75.0 | 41.7 | 75.0 | 58.3 | – |
| step3_rerank | 75.0 | 56.2 | 87.5 | 58.3 | – |
| step6_reorder | 81.2 | 37.5 | 88.5 | 68.8 | – |
| production | 75.0 | 37.5 | 88.5 | 56.2 | – |

