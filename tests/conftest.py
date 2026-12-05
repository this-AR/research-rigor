"""Tiny projects with hand-written pipelines. Expected results come from how each
pipeline is constructed (the oracle), never from research-rigor's own output."""
from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import pytest

PAPERS = [
    # paper_id, title, abstract
    ("p1", "graph neural ranking", "citation network embedding"),
    ("p2", "graph sampling", "random walk citation"),
    ("p3", "speech models", "acoustic transformer"),
    ("p4", "speech recognition", "citation of acoustic work"),
    ("p5", "image retrieval", "visual embedding network"),
    ("p6", "image ranking", "transformer retrieval"),
]
QUERIES = [("q1", "graph citation"), ("q2", "speech acoustic"), ("q3", "image embedding")]
QRELS = [("q1", "p1", 1), ("q1", "p2", 2), ("q2", "p3", 1), ("q3", "p5", 2), ("q3", "p6", 1),
         ("q2", "p4", 0)]  # grade 0 = judged non-relevant (TREC style)

HEADER = '''
import argparse, csv, json, random, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--papers", "--queries", "--qrels", "--out"):
    ap.add_argument(a, required=True)
args = ap.parse_args()
read = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
papers, queries, qrels = read(args.papers), read(args.queries), read(args.qrels)
rel, grade = {}, {}
for r in qrels:
    if float(r["grade"]) > 0:
        rel.setdefault(r["query_id"], set()).add(r["paper_id"])
        grade[(r["query_id"], r["paper_id"])] = float(r["grade"])
def overlap(q, text):
    return len(set(q.split()) & set(text.split()))
def write(rankings, extra=None):
    out = Path(args.out)
    with open(out / "ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\\n"); w.writerow(["query_id", "item_id", "rank"])
        for q, items in rankings.items():
            for i, p in enumerate(items, 1):
                w.writerow([q, p, i])
    scored = [q for q in rankings if rel.get(q)]
    m = {"recall_at_10": sum(len(set(rankings[q][:10]) & rel[q]) / len(rel[q]) for q in scored) / len(scored)}
    m.update(extra or {})
    (out / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
'''

PIPELINES = {
    "clean": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"]), p["paper_id"]))] for q in queries})
''',
    "leaky": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"] + " " + p["abstract"]), p["paper_id"]))] for q in queries})
''',
    # Abstract used only to break ties: rankings change, Recall@10 over 6 papers cannot.
    "tiebreak": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"]), len(p["abstract"]), p["paper_id"]))] for q in queries})
''',
    # Ignores the path it is given and reads the original file: interventions never reach it.
    "hardcoded": HEADER + '''
papers = read("data/papers.csv")
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"] + " " + p["abstract"]), p["paper_id"]))] for q in queries})
''',
    "random": HEADER + '''
items = [p["paper_id"] for p in papers]
write({q["query_id"]: random.sample(items, len(items)) for q in queries})
''',
    "fails": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in papers] for q in queries})
sys.exit(1)
''',
    # Peeks at the evaluation labels to put relevant papers first.
    "labelpeek": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (p["paper_id"] not in rel.get(q["query_id"], set()), -overlap(q["text"], p["title"]), p["paper_id"]))] for q in queries})
''',
    # Caches abstract-derived scores on disk (outside its output folder) and reuses
    # them; title scores are computed fresh. Defeats a title-only positive control.
    "cached": HEADER + '''
cache = Path("abstract_cache.json")
if cache.exists():
    ab = json.loads(cache.read_text())
else:
    ab = {q["query_id"] + "|" + p["paper_id"]: overlap(q["text"], p["abstract"]) for q in queries for p in papers}
    cache.write_text(json.dumps(ab))
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"]) - ab[q["query_id"] + "|" + p["paper_id"]], p["paper_id"]))] for q in queries})
''',
    # Hard-coded path (interventions never reach it) plus a run-time value that differs every run.
    "hardcoded_timed": HEADER + '''
import time
papers = read("data/papers.csv")
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"] + " " + p["abstract"]), p["paper_id"]))] for q in queries}, extra={"elapsed_s": time.perf_counter()})
''',
    # Independent nDCG@10 implementation with LINEAR gain, written separately from research_rigor.
    "ndcg": HEADER + '''
import math
rk = {q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"]), p["paper_id"]))] for q in queries}
def ndcg(q):
    dcg = sum(grade.get((q, p), 0) / math.log2(i + 2) for i, p in enumerate(rk[q][:10]))
    ideal = sorted((g for (qq, _), g in grade.items() if qq == q), reverse=True)[:10]
    return dcg / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
qs = [q for q in rk if rel.get(q)]
write(rk, extra={"ndcg_at_10": sum(ndcg(q) for q in qs) / len(qs)})
''',
    # Writes a training number next to the real metric.
    "twonumbers": HEADER + '''
write({q["query_id"]: [p["paper_id"] for p in sorted(papers, key=lambda p: (-overlap(q["text"], p["title"]), p["paper_id"]))] for q in queries}, extra={"training_recall": 0.9})
''',
}


def _write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def contract_dict(**over):
    c = {
        "schema_version": "0.1", "experiment_id": "t", "question": "Can titles rank papers?",
        "task": "ranking", "analysis_intent": "exploratory",
        "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [{"id": "papers", "path": "data/papers.csv", "row_id": "paper_id"},
                   {"id": "queries", "path": "data/queries.csv", "row_id": "query_id"},
                   {"id": "qrels", "path": "data/qrels.csv"}],
        "information_policy": {"model_inputs": ["papers.title", "queries.text"],
                               "forbidden_model_inputs": ["papers.abstract"],
                               "evaluation_inputs": ["qrels"]},
        "pipeline": {"argv": ["{python}", "pipeline.py", "--papers", "{input:papers}", "--queries",
                              "{input:queries}", "--qrels", "{input:qrels}", "--out", "{out}"],
                     "code": ["pipeline.py"], "env": {"PYTHONHASHSEED": "0"}, "timeout_s": 60,
                     "outputs": [{"id": "ranking", "path": "ranking.csv", "format": "ranking_csv"},
                                 {"id": "metrics", "path": "metrics.json", "format": "json"}]},
        "required_outputs": [{"id": "primary_recall", "metric": "recall_at_k", "k": 10,
                              "aggregation": "macro_by_query", "empty_relevance_policy": "exclude_and_count",
                              "candidate_policy": "full_declared_corpus", "split": "final",
                              "ranking_output": "ranking",
                              "relevance": {"input": "qrels", "query_col": "query_id", "item_col": "paper_id"}}],
    }
    c.update(over)
    return c


@pytest.fixture
def make_project(tmp_path):
    def make(pipeline: str, **contract_over):
        root = tmp_path / pipeline
        _write_csv(root / "data/papers.csv", ["paper_id", "title", "abstract"], PAPERS)
        _write_csv(root / "data/queries.csv", ["query_id", "text"], QUERIES)
        _write_csv(root / "data/qrels.csv", ["query_id", "paper_id", "grade"], QRELS)
        (root / "pipeline.py").write_text(textwrap.dedent(PIPELINES[pipeline]), encoding="utf-8")
        (root / "rigor").mkdir(parents=True, exist_ok=True)
        (root / "rigor/contract.json").write_text(json.dumps(contract_dict(**contract_over)), encoding="utf-8")
        from research_rigor.contract import load
        return load(root / "rigor/contract.json")
    return make
