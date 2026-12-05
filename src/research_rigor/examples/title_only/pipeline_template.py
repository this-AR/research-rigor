"""Rank papers for each query with TF-IDF cosine similarity on paper text.

Method as described in the write-up: a TITLE-ONLY representation of each paper.
Writes ranking.csv (top 100 per query) and metrics.json (Recall@10 and @100,
macro-averaged over queries that have at least one relevant paper).
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

# Text fields used to represent a paper.
TEXT_COLUMNS = __TEXT_COLUMNS__
TOP_N = 100


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tfidf(docs, idf):
    vec = {t: c * idf.get(t, 0.0) for t, c in Counter(docs).items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: v / norm for t, v in vec.items()}


def recall(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    papers = read_csv(args.papers)
    queries = read_csv(args.queries)
    doc_tokens = {p["paper_id"]: tokens(" ".join(p[c] for c in TEXT_COLUMNS)) for p in papers}
    df = Counter(t for toks in doc_tokens.values() for t in set(toks))
    n = len(doc_tokens)
    idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
    doc_vecs = {pid: tfidf(toks, idf) for pid, toks in doc_tokens.items()}

    out = Path(args.out)
    rankings = {}
    with open(out / "ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query_id", "item_id", "rank"])
        for q in queries:
            qv = tfidf(tokens(q["text"]), idf)
            scored = sorted(((-sum(qv.get(t, 0) * v for t, v in dv.items()), pid)
                             for pid, dv in doc_vecs.items()))  # ties broken by paper_id
            ranked = [pid for _, pid in scored[:TOP_N]]
            rankings[q["query_id"]] = ranked
            for r, pid in enumerate(ranked, start=1):
                w.writerow([q["query_id"], pid, r])

    relevant = {}
    for row in read_csv(args.qrels):
        relevant.setdefault(row["query_id"], set()).add(row["paper_id"])
    scored_q = [q for q in rankings if relevant.get(q)]
    metrics = {
        "recall_at_10": sum(recall(rankings[q], relevant[q], 10) for q in scored_q) / len(scored_q),
        "recall_at_100": sum(recall(rankings[q], relevant[q], 100) for q in scored_q) / len(scored_q),
        "n_queries_scored": len(scored_q),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
