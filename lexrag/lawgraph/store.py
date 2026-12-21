"""The law graph in LadybugDB, an embedded graph database: (:Provision)-[:REFERS_TO]->(:Provision).

links.jsonl (in the repo, readable in a diff) is the source; the database file is built from it once and then opened
read-only. Its name carries a hash of links.jsonl and the database version, so a stale file is never opened.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from lexrag.lawgraph.extract import Link
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log

LINKS = Path(__file__).with_name("links.jsonl")
MEMORY = 32 << 20                                     # the graph is ~1 MB; the default takes most of the machine's memory
_lock = threading.Lock()
_connection = None
_failed = False


@dataclass(frozen=True)
class Neighbour:
    seed: str
    ref: str
    out: bool                  # True: the seed refers to it. False: it refers to the seed
    quote: str
    broad: bool


def write_links(links: list[Link], path: Path = LINKS) -> None:
    path.write_text("".join(json.dumps(asdict(x), ensure_ascii=False) + "\n" for x in links), encoding="utf-8")


def read_links(path: Path = LINKS) -> list[Link]:
    return [Link(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def graph_file() -> Path:
    folder = Path(os.getenv("LEXRAG_GRAPH_DIR") or Path(__file__).resolve().parents[2] / ".cache" / "lawgraph")
    key = hashlib.sha256(LINKS.read_bytes() + version("ladybug").encode()).hexdigest()[:12]
    return folder / f"law-{key}.lbug"


def build(path: Path | None = None) -> Path:
    """Create the database file. Written next to its final place and moved there, so nobody opens half a graph."""
    import ladybug

    path, links = path or graph_file(), read_links()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / "law.lbug"
        db = ladybug.Database(str(draft), buffer_pool_size=MEMORY * 2)
        conn = ladybug.Connection(db)
        conn.execute("CREATE NODE TABLE Provision(ref STRING PRIMARY KEY, act STRING)")
        conn.execute("CREATE REL TABLE REFERS_TO(FROM Provision TO Provision, quote STRING, broad BOOLEAN)")
        refs = sorted({r for x in links for r in (x.source, x.target)})
        conn.execute("UNWIND $rows AS r CREATE (:Provision {ref: r.ref, act: r.act})",
                     {"rows": [{"ref": r, "act": r.partition("/")[0]} for r in refs]})
        conn.execute("UNWIND $rows AS r MATCH (a:Provision {ref: r.source}), (b:Provision {ref: r.target}) "
                     "CREATE (a)-[:REFERS_TO {quote: r.quote, broad: r.broad}]->(b)", {"rows": [asdict(x) for x in links]})
        conn.close()
        db.close()
        os.replace(draft, path)
    return path


def _open():
    global _connection
    if _connection is None:
        import ladybug

        path = graph_file()
        if not path.exists():
            build(path)
        _connection = ladybug.Connection(ladybug.Database(str(path), read_only=True, buffer_pool_size=MEMORY), num_threads=1)
    return _connection


def neighbours(refs: list[str]) -> list[Neighbour]:
    """Provisions one link away from any of `refs`, in both directions. The graph only adds to search, so if it cannot
    be read the answer is given without it."""
    global _failed
    if not refs or _failed:
        return []
    try:
        with _lock:
            return _read(_open(), refs)
    except Exception as e:  # noqa: BLE001
        _failed = True
        log.error("law graph unavailable; answering without it", error=str(e)[:300])
        return []


def _read(conn, refs: list[str]) -> list[Neighbour]:
    out = []
    for is_out, pattern in ((True, "(a:Provision)-[l:REFERS_TO]->(b:Provision)"),
                            (False, "(a:Provision)<-[l:REFERS_TO]-(b:Provision)")):
        result = conn.execute(f"MATCH {pattern} WHERE a.ref IN $refs RETURN a.ref, b.ref, l.quote, l.broad "
                              "ORDER BY a.ref, b.ref", {"refs": refs})
        while result.has_next():
            seed, ref, quote, broad = result.get_next()
            out.append(Neighbour(seed, ref, is_out, quote, broad))
    return out
