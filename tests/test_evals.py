"""Eval framework tests: metric maths (hand-computed), judge scoring, κ, test set validation and splits."""
import math

import pytest

from evals.judges.calibrate import cohen_kappa
from evals.judges.judge import scores_from_verdict
from evals.metrics.generation import citation_metrics, refusal_metrics
from evals.metrics.retrieval import hit_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k, retrieval_metrics
from evals.run import summarise
from evals.testset import TestItem, assign_splits

A, B, C = "bns/section-103", "bns/section-104", "bns/section-105"
RANKED = [{B}, {A, B}, {"x/1"}, {C}, {"x/2"}]       # chunk 2 covers A (and B); chunk 4 covers C


# --- retrieval ---------------------------------------------------------------------------------------------
def test_hit_recall_mrr():
    gold = {A, C}
    assert hit_at_k(RANKED, gold, 1) == 0.0
    assert hit_at_k(RANKED, gold, 2) == 1.0
    assert recall_at_k(RANKED, gold, 2) == 0.5          # A found, C not yet
    assert recall_at_k(RANKED, gold, 5) == 1.0
    assert mrr(RANKED, gold) == 0.5                     # first relevant at rank 2
    assert precision_at_k(RANKED, gold, 5) == 0.4


def test_ndcg_matches_hand_computation():
    gold = {A, C}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)           # relevant at ranks 2 and 4
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, gold, 5) == pytest.approx(dcg / idcg)


def test_ndcg_does_not_reward_duplicates():
    gold = {A}
    assert ndcg_at_k([{A}, {A}, {A}], gold, 3) == pytest.approx(1.0)
    assert ndcg_at_k([{"x"}, {A}, {A}], gold, 3) == pytest.approx(1 / math.log2(3))


def test_retrieval_metrics_keys_and_empty():
    m = retrieval_metrics([], {A})
    assert m["mrr"] == 0 and m["hit@5"] == 0 and m["recall@5"] == 0 and m["precision@5"] == 0
    assert {"hit@1", "recall@3", "ndcg@5"} <= set(retrieval_metrics(RANKED, {A}))


# --- generation --------------------------------------------------------------------------------------------
def test_refusal_metrics():
    assert refusal_metrics(False, False) == {"correct_decision": 1.0, "false_refusal": 0.0, "missed_refusal": 0.0}
    assert refusal_metrics(False, True)["false_refusal"] == 1.0
    assert refusal_metrics(True, False)["missed_refusal"] == 1.0


def test_citation_metrics():
    ans = {"answer": "Murder is punished with death [1]. It also carries a fine. Done.", "grounded": True,
           "citations": [{"ref": A}, {"ref": B}]}
    m = citation_metrics(ans, {A})
    assert m["cited_gold"] == 1.0 and m["citation_ref_precision"] == 0.5 and m["grounded"] == 1.0
    assert m["citation_coverage"] == pytest.approx(1 / 2)   # "Done." is too short to count as a claim


def test_scores_from_verdict():
    v = {"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}],
         "correctness": 5, "relevance": 3, "citation_checks": [{"marker": 1, "supports_claim": True}]}
    s = scores_from_verdict(v, has_reference=True)
    assert s == {"faithfulness": 0.5, "correctness": 1.0, "relevance": 0.5, "citation_support": 1.0}
    assert "correctness" not in scores_from_verdict(v, has_reference=False)


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    # 8/10 agreement, both say yes 50% of the time → κ = (0.8 − 0.5) / 0.5 = 0.6
    h = [True] * 5 + [False] * 5
    j = [True] * 4 + [False] + [True] + [False] * 4
    assert cohen_kappa(h, j) == pytest.approx(0.6)


def test_summarise_overall_and_by_type():
    rows = [{"qtype": "factual", "metrics": {"mrr": 1.0}}, {"qtype": "factual", "metrics": {"mrr": 0.0}},
            {"qtype": "unanswerable", "metrics": {"correct_decision": 1.0}}]
    s = summarise(rows)
    assert s["overall"]["mrr"] == 0.5 and s["overall"]["n"] == 3 and s["overall"]["n_answerable"] == 2
    assert s["by_qtype"]["unanswerable"]["correct_decision"] == 1.0


# --- test set ----------------------------------------------------------------------------------------------
def test_testitem_validation():
    TestItem(qid="x", qtype="unanswerable", question="GST on cars?")
    with pytest.raises(ValueError):
        TestItem(qid="x", qtype="unanswerable", question="q", relevant_refs=[A])
    with pytest.raises(ValueError):
        TestItem(qid="x", qtype="factual", question="q")
    with pytest.raises(ValueError):
        TestItem(qid="x", qtype="conversational", question="and then?", relevant_refs=[A])
    item = TestItem(qid="x", qtype="conversational", question="and then?", relevant_refs=[A],
                    standalone_question="What happens next under s.103?",
                    chat_history=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    assert item.retrieval_question.startswith("What happens")


def test_assign_splits_is_stratified_deterministic_and_prefers_trusted():
    items = [TestItem(qid=f"s{i}", qtype="factual", question=f"q{i}", relevant_refs=[A], source="synthetic")
             for i in range(40)]
    items += [TestItem(qid=f"h{i}", qtype="factual", question=f"h{i}", relevant_refs=[A], source="human")
              for i in range(5)]
    items += [TestItem(qid=f"u{i}", qtype="unanswerable", question=f"u{i}", source="synthetic") for i in range(15)]
    dev = [i.qid for i in assign_splits(items, dev_size=12) if i.split == "dev"]
    assert dev == [i.qid for i in assign_splits(items, dev_size=12) if i.split == "dev"]   # deterministic
    assert all(f"h{i}" in dev for i in range(5))                                          # humans first
    assert sum(q.startswith("u") for q in dev) == 3                                       # 15/60 of 12
