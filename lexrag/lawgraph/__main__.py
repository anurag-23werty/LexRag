"""uv run python -m lexrag.lawgraph extract   read the acts in data/corpus and write links.jsonl
uv run python -m lexrag.lawgraph build     build the LadybugDB file from links.jsonl (the Docker image does this)"""
import sys

from lexrag.lawgraph import store

if sys.argv[1:] == ["extract"]:
    from lexrag.ingestion.structure import ACTS, parse_statute
    from lexrag.lawgraph.extract import extract

    links = extract([p for act in ACTS for p in parse_statute(f"data/corpus/{act}.pdf", act)])
    store.write_links(links)
    print(f"{len(links)} links from {len({x.source for x in links})} provisions")
elif sys.argv[1:] == ["build"]:
    print(store.build())
else:
    sys.exit(__doc__)
