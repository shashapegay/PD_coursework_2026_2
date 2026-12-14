"""Build the reproducible local LitSearch subset from three MTEB Parquet files."""

import argparse
import gzip
import json
import random
from pathlib import Path

POOL_SIZE = 2500
SEED = 2026


def build_subset(corpus, queries, qrels):
    """Keep searchable gold papers and sample the rest of the searchable corpus."""
    docs = {}
    seen = set()
    for row in corpus:
        doc_id = row["_id"]
        if doc_id in seen:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        seen.add(doc_id)
        title = " ".join((row["title"] or "").split())
        abstract = " ".join((row["text"] or "").split())
        if title or abstract:
            docs[doc_id] = {"id": doc_id, "title": title, "abstract": abstract}

    query_ids = {row["_id"] for row in queries}
    positive = {(row["query-id"], row["corpus-id"]) for row in qrels if row["score"] > 0}
    if len(query_ids) != len(queries) or {qid for qid, _ in positive} != query_ids:
        raise ValueError("Queries and positive judgments must match")
    if not {doc_id for _, doc_id in positive} <= seen:
        raise ValueError("Positive judgments reference unknown documents")

    usable_pairs = sorted((qid, doc_id) for qid, doc_id in positive if doc_id in docs)
    usable_queries = {qid for qid, _ in usable_pairs}
    targets = {doc_id for _, doc_id in usable_pairs}
    if not len(targets) <= POOL_SIZE <= len(docs):
        raise ValueError("Corpus cannot supply the requested pool size")
    others = sorted(docs.keys() - targets)
    selected = targets | set(random.Random(SEED).sample(others, POOL_SIZE - len(targets)))
    return {
        "docs": [docs[doc_id] for doc_id in sorted(selected)],
        "queries": sorted((row for row in queries if row["_id"] in usable_queries),
                          key=lambda row: int(row["_id"][1:])),
        "positive_pairs": usable_pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with corpus, queries and qrels Parquet files")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("litsearch.json.gz"))
    args = parser.parse_args()
    import pyarrow.parquet as pq

    queries = pq.read_table(args.source / "queries.parquet").to_pylist()
    qrels = pq.read_table(args.source / "qrels.parquet").to_pylist()
    corpus = pq.ParquetFile(args.source / "corpus.parquet")
    rows = (doc for batch in corpus.iter_batches(columns=["_id", "title", "text"]) for doc in batch.to_pylist())
    payload = build_subset(rows, queries, qrels)
    with args.output.open("wb") as target, gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
        compressed.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    targets = {doc_id for _, doc_id in payload["positive_pairs"]}
    print(f"{len(payload['docs'])} documents, {len(targets)} target papers, "
          f"{len(payload['queries'])} queries, {len(payload['positive_pairs'])} positive pairs")


if __name__ == "__main__":
    main()
