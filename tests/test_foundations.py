"""Phase 0 smoke tests: storage, v0 bug fixes, database."""
import pytest

from lexrag.storage.local_store import LocalStore


# --- storage -------------------------------------------------------------
def test_local_store_roundtrip(tmp_path):
    store = LocalStore(tmp_path)
    store.put("uploads", "sessions/abc/file.pdf", b"%PDF-1.4")
    assert store.exists("uploads", "sessions/abc/file.pdf")
    assert store.get("uploads", "sessions/abc/file.pdf") == b"%PDF-1.4"
    store.delete("uploads", ["sessions/abc/file.pdf"])
    assert not store.exists("uploads", "sessions/abc/file.pdf")


@pytest.mark.parametrize("bucket,key", [("nope", "a.pdf"), ("uploads", "../etc/passwd"), ("uploads", "/abs")])
def test_local_store_rejects_bad_keys(tmp_path, bucket, key):
    with pytest.raises(ValueError):
        LocalStore(tmp_path).put(bucket, key, b"x")


# --- v0 bug fixes ----------------------------------------------------------
def test_fingerprint_unique_per_chunk():
    from lexrag.legacy.ingestion import FaissManager

    md = {"source": "data/a.pdf", "page": 1}
    assert FaissManager._fingerprint("chunk one", md) != FaissManager._fingerprint("chunk two", md)
    assert FaissManager._fingerprint("same", md) == FaissManager._fingerprint("same", md)


def test_upload_keeps_original_filename(tmp_path):
    import io

    from lexrag.utils.file_io import save_uploaded_files

    f = io.BytesIO(b"hello")
    f.name = "Constitution Of India.txt"
    [path] = save_uploaded_files([f], tmp_path)
    assert path.name.startswith("constitution_of_india_")
    assert path.read_bytes() == b"hello"


def test_unsupported_extension_skipped(tmp_path):
    import io

    from lexrag.utils.file_io import save_uploaded_files

    f = io.BytesIO(b"x")
    f.name = "data.xlsx"
    assert save_uploaded_files([f], tmp_path) == []


# --- database (skipped if Postgres isn't running) --------------------------
def _db_available() -> bool:
    from sqlalchemy.exc import OperationalError

    from lexrag.db.session import ping

    try:
        return ping()
    except OperationalError:
        return False


@pytest.mark.skipif(not _db_available(), reason="Postgres not running (docker compose up -d)")
def test_schema_and_pgvector():
    from sqlalchemy import text

    from lexrag.db.session import get_engine, init_db

    init_db()  # idempotent
    with get_engine().connect() as conn:
        tables = set(conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname='public'")).scalars())
        assert {"documents", "chunks", "images", "testset", "eval_runs", "eval_results"} <= tables
        dist = conn.execute(text("SELECT '[1,0]'::vector <=> '[0,1]'::vector")).scalar()
        assert dist == pytest.approx(1.0)
