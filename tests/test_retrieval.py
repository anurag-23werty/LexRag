"""Retrieval tests. Unit tests are pure; integration tests need the indexed DB (and cached query embeddings
or a Mistral key)."""
import pytest

from lexrag.retrieval.hybrid import rrf_fuse
from lexrag.retrieval.pipeline import PipelineConfig, list_pipelines, load_config_dict
from lexrag.retrieval.post import long_context_reorder
from lexrag.retrieval.types import RetrievedChunk


def rc(i: int) -> RetrievedChunk:
    return RetrievedChunk(id=i, content=f"chunk {i}", refs=[f"x/section-{i}"], structure_path=None, act="x", page=1)


# --- unit --------------------------------------------------------------------------------------------------
def test_rrf_rewards_agreement():
    dense = [rc(1), rc(2), rc(3)]
    sparse = [rc(3), rc(4), rc(1)]
    fused = rrf_fuse({"dense": dense, "sparse": sparse}, rrf_k=60)
    ids = [c.id for c in fused]
    assert ids[:2] == [1, 3]          # in both lists beats a single first place
    assert set(ids) == {1, 2, 3, 4}
    top = fused[0]
    assert top.ranks["rrf"] == 1 and top.score == pytest.approx(1 / 61 + 1 / 63)


def test_rrf_weights():
    fused = rrf_fuse({"dense": [rc(1)], "sparse": [rc(2)]}, weights={"sparse": 2.0})
    assert [c.id for c in fused] == [2, 1]


def test_long_context_reorder_puts_best_at_edges():
    ordered = long_context_reorder([rc(i) for i in range(1, 6)])
    assert [c.id for c in ordered] == [1, 3, 5, 4, 2]


def test_all_pipeline_configs_load():
    names = list_pipelines()
    assert {"baseline", "full", "step3_rerank"} <= set(names)
    for name in names:
        PipelineConfig(**load_config_dict(name))


def test_extends_merges_only_changed_keys():
    base = PipelineConfig(**load_config_dict("step2_hybrid"))
    step = PipelineConfig(**load_config_dict("step3_rerank"))
    assert step.retrieval == base.retrieval           # inherited
    assert step.rerank.enabled and not base.rerank.enabled
    assert step.post.mmr is None and base.post.mmr is not None
    assert PipelineConfig(**load_config_dict("baseline")).chunking.index_version == "recursive@v1"
    assert PipelineConfig(**load_config_dict("full")).chunking.index_version == "parent_child+ctx_struct@v1"


# --- integration -------------------------------------------------------------------------------------------
def _indexed() -> bool:
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from lexrag.db.session import get_engine

    try:
        with get_engine().connect() as conn:
            return bool(conn.execute(text(
                "SELECT 1 FROM chunks WHERE index_version = 'parent_child+ctx_struct@v1' LIMIT 1")).scalar())
    except (OperationalError, ProgrammingError):
        return False


needs_index = pytest.mark.skipif(not _indexed(), reason="corpus not indexed (scripts/ingest.py)")


@needs_index
@pytest.mark.parametrize("query,ref,max_rank", [
    ("right to life", "constitution/article-21", 1),
    ("what is the punishment for murder", "bns/section-103", 3),
])
def test_phase2_exit_criteria(query, ref, max_rank):
    from lexrag.retrieval.pipeline import load_pipeline

    chunks = load_pipeline("full").retrieve(query)
    ranks = [i for i, c in enumerate(chunks, 1) if ref in c.refs]
    assert ranks and ranks[0] <= max_rank, [c.refs for c in chunks]


@needs_index
def test_act_filter_and_full_k():
    from lexrag.retrieval.pipeline import load_pipeline
    from lexrag.retrieval.types import Filters

    chunks = load_pipeline("step2_hybrid", final_k=8, post={"mmr": None}).retrieve("theft", Filters(acts=["bns"]))
    assert len(chunks) == 8                            # HNSW iterative scan: filters don't shrink results
    assert all(c.act == "bns" for c in chunks)


@needs_index
def test_parent_child_returns_whole_provisions():
    from lexrag.retrieval.pipeline import load_pipeline

    chunks = load_pipeline("step5_parent_child").retrieve("what is the punishment for murder")
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.parent_id is None for c in chunks)     # parents, not children
