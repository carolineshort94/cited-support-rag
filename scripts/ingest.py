"""Chunk data/docs and load them into Weaviate. Run: python -m scripts.ingest"""

from collections import Counter
from pathlib import Path

from cited_support_rag.chunker import chunk_docs
from cited_support_rag.config import Settings
from cited_support_rag.db import connect, create_collection, load


def main() -> None:
    s = Settings()
    chunks = chunk_docs(Path("data/docs"))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk_id"

    with connect(s) as client:
        collection = create_collection(client, s.collection)
        load(chunks, collection)
        stored = collection.aggregate.over_all(total_count=True).total_count

    for doc_id, n in sorted(Counter(c.doc_id for c in chunks).items()):
        print(f"{doc_id:<22} {n:>3} chunks")
    print(f"{'total':<22} {len(chunks):>3} chunks, {stored} stored in '{s.collection}'")
    if stored != len(chunks):
        raise SystemExit("stored count does not match: re-run ingest")


if __name__ == "__main__":
    main()
