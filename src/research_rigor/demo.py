"""`rigor demo title-only`: a synthetic reconstruction of a real undeclared-input error.

A paper recommender is described as title-only. One implementation also reads
abstracts through a text-field list carried over from an earlier experiment.
Both run on a small seeded corpus; every number shown is produced by execution.
"""
from __future__ import annotations

import csv
import random
from importlib import resources
from pathlib import Path

from .check import run_check
from .claims import add_claim
from .contract import load
from .probe import run_probe
from .report import render_markdown
from .runs import execute
from .util import atomic_write_json, atomic_write_text

SYLLABLES = ["ka", "lo", "mi", "ner", "sto", "vex", "qua", "ril", "pon", "dax", "tem", "bu",
             "zor", "fi", "gal", "hep", "jun", "wy", "ost", "cre"]
VARIANTS = {
    "fixed": '["title"]',
    "buggy": '["title", "abstract"]  # carried over from the earlier full-text experiment',
}


def _words(rng: random.Random, n: int, used: set[str]) -> list[str]:
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SYLLABLES) for _ in range(rng.choice((2, 3))))
        if w not in used:
            used.add(w)
            out.append(w)
    return out


def generate_corpus(data_dir: Path, seed: int = 7) -> dict:
    """Topics split into facets; queries ask about a facet; facet words are always in
    the abstract but only sometimes in the title."""
    rng, used = random.Random(seed), set()
    generic = _words(rng, 150, used)
    papers, queries, qrels = [], [], []
    pid = 0
    for t in range(20):
        topic = _words(rng, 8, used)
        facets = [_words(rng, 3, used) for _ in range(4)]
        for fct, facet in enumerate(facets):
            qid = f"q{t:02d}{fct}"
            queries.append({"query_id": qid, "text": " ".join(facet[:2] + [rng.choice(topic)])})
            for _ in range(6):
                pid += 1
                paper_id = f"p{pid:04d}"
                title = [rng.choice(topic)] + rng.sample(generic, 3)
                if rng.random() < 0.4:  # facet words reach the title only sometimes
                    title.append(rng.choice(facet))
                rng.shuffle(title)
                abstract = (rng.sample(topic, 4) + [w for w in facet if rng.random() < 0.5]
                            + rng.sample(facets[(fct + 1) % 4], 2) + rng.sample(generic, 14))
                rng.shuffle(abstract)
                papers.append({"paper_id": paper_id, "title": " ".join(title), "abstract": " ".join(abstract)})
                qrels.append({"query_id": qid, "paper_id": paper_id})
    for extra in range(3):  # queries with no relevant paper: excluded and counted, per the contract
        queries.append({"query_id": f"qx{extra}", "text": " ".join(rng.sample(generic, 3))})
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("papers", papers), ("queries", queries), ("qrels", qrels)):
        with open(data_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return {"papers": len(papers), "queries": len(queries), "relevance_pairs": len(qrels)}


def contract_for(name: str) -> dict:
    return {
        "schema_version": "0.1",
        "experiment_id": f"title-only-ranker-{name}",
        "question": "How well can paper titles alone rank the relevant papers for a query?",
        "task": "ranking",
        "analysis_intent": "exploratory",
        "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [
            {"id": "papers", "path": "data/papers.csv", "format": "csv", "row_id": "paper_id"},
            {"id": "queries", "path": "data/queries.csv", "format": "csv", "row_id": "query_id"},
            {"id": "qrels", "path": "data/qrels.csv", "format": "csv"},
        ],
        "information_policy": {
            "model_inputs": ["papers.title", "queries.text"],
            "join_keys": ["papers.paper_id", "queries.query_id"],
            "forbidden_model_inputs": ["papers.abstract"],
            "evaluation_inputs": ["qrels"],
        },
        "pipeline": {
            "argv": ["{python}", "pipeline.py", "--papers", "{input:papers}", "--queries", "{input:queries}",
                     "--qrels", "{input:qrels}", "--out", "{out}"],
            "code": ["pipeline.py"],
            "scope": "full_procedure",
            "workdir": "isolated",
            "env": {"PYTHONHASHSEED": "0"},
            "timeout_s": 300,
            "outputs": [
                {"id": "ranking", "path": "ranking.csv", "format": "ranking_csv"},
                {"id": "metrics", "path": "metrics.json", "format": "json"},
            ],
        },
        "required_outputs": [{
            "id": "primary_recall", "metric": "recall_at_k", "k": 10, "aggregation": "macro_by_query",
            "empty_relevance_policy": "exclude_and_count", "candidate_policy": "full_declared_corpus",
            "split": "final", "ranking_output": "ranking",
            "relevance": {"input": "qrels", "query_col": "query_id", "item_col": "paper_id"},
        }],
    }


def run_demo(out: Path) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new folder (existing evidence is never overwritten)")
    template = resources.files("research_rigor.examples.title_only").joinpath("pipeline_template.py").read_text("utf-8")
    summary = {"corpus": None, "variants": {}}
    for name, columns in VARIANTS.items():
        root = out / name
        summary["corpus"] = generate_corpus(root / "data")
        atomic_write_text(root / "pipeline.py", template.replace("__TEXT_COLUMNS__", columns))
        atomic_write_json(root / "rigor" / "contract.json", contract_for(name))
        atomic_write_text(root / "rigor" / "notes.md",
                          "# Notes\n\nSynthetic reconstruction inspired by a real error: a recommender "
                          "described as title-only that also read abstracts.\n")
        c = load(root / "rigor" / "contract.json")
        run = execute(c, label="main")
        if run["status"] != "complete":
            raise RuntimeError(f"{name} pipeline failed: {run['incomplete_reasons']}")
        from .util import read_json  # local import keeps module import light
        metrics = read_json(root / [o for o in run["outputs"] if o["id"] == "metrics"][0]["path"])
        add_claim(c, {"id": "recall10", "output": "primary_recall", "run_id": run["run_id"],
                      "artifact": "metrics", "key": "/recall_at_10", "value": round(metrics["recall_at_10"], 3),
                      "decimals": 3, "statement": "Title-only Recall@10 (macro over queries)"})
        probe = run_probe(c, ["papers.abstract"], "ranking")
        label_probe = run_probe(c, ["qrels.paper_id"], "ranking")
        res = run_check(c)
        atomic_write_text(root / "rigor-report.md", render_markdown(res))
        summary["variants"][name] = {
            "recall_at_10": round(metrics["recall_at_10"], 3),
            "probe_abstract": probe["result"],
            "probe_labels": label_probe["result"],
            "outcome": res["outcome"],
            "exit_code": res["exit_code"],
            "report": f"{name}/rigor-report.md",
        }
    lines = ["# Demo: a title-only claim that does not hold", "",
             "Synthetic reconstruction inspired by a real error. All numbers below were produced by "
             "running the two pipelines on the generated corpus.", "",
             "| Variant | Reported Recall@10 | Abstract probe | Label (qrels) probe | Outcome |", "|---|---|---|---|---|"]
    for name, v in summary["variants"].items():
        lines.append(f"| {name} | {v['recall_at_10']} | {v['probe_abstract']} | {v['probe_labels']} | {v['outcome']} |")
    lines += ["", "The buggy variant scores higher *because* it reads abstracts, which its method says it "
              "does not use. Open each variant's `rigor-report.md` for the evidence."]
    atomic_write_text(out / "SUMMARY.md", "\n".join(lines) + "\n")
    return summary
