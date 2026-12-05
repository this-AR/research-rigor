"""Read pipeline outputs, recompute supported metrics, and compare outputs.

Comparisons look at the outputs themselves (rankings, predictions), not at an
aggregate score: two different rankings can have the same Recall@k.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


class OutputError(Exception):
    pass


def read_ranking(path: Path) -> dict[str, list[str]]:
    """ranking_csv: columns query_id, item_id, rank. Per query, ranks must be exactly 1..n
    (no gaps, ties, zeros or negatives) and no item may repeat.
    Error messages cite line numbers, never raw ids, because they can reach shared reports."""
    rows: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"query_id", "item_id", "rank"} - set(reader.fieldnames or [])
        if missing:
            raise OutputError(f"{path.name}: ranking_csv needs columns query_id,item_id,rank; missing {sorted(missing)}")
        for line_no, r in enumerate(reader, start=2):
            try:
                rank = int(r["rank"])
            except ValueError:
                raise OutputError(f"{path.name}:{line_no}: rank is not an integer") from None
            rows[r["query_id"]].append((rank, r["item_id"], line_no))
    ranking = {}
    for qid, items in rows.items():
        items.sort()
        ranks = [r for r, _, _ in items]
        ids = [i for _, i, _ in items]
        first_line = min(ln for _, _, ln in items)
        if ranks != list(range(1, len(ranks) + 1)):
            raise OutputError(f"{path.name}: the query first seen on line {first_line} has ranks that are not "
                              "exactly 1..n (gap, tie, zero or negative rank)")
        if len(set(ids)) != len(ids):
            raise OutputError(f"{path.name}: the query first seen on line {first_line} lists an item twice")
        ranking[qid] = ids
    return ranking


def read_column(path: Path, column: str) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise OutputError(f"{path.name}: no column {column!r}")
        return sorted({r[column] for r in reader})


def read_predictions(path: Path) -> dict[str, str]:
    """predictions_csv: columns id, prediction. Values compared as strings."""
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"id", "prediction"} <= set(reader.fieldnames or []):
            raise OutputError(f"{path.name}: predictions_csv needs columns id,prediction")
        for line_no, r in enumerate(reader, start=2):
            if r["id"] in out:
                raise OutputError(f"{path.name}:{line_no}: an id appears twice")
            out[r["id"]] = r["prediction"]
    return out


def read_graded_relevance(path: Path, query_col: str, item_col: str,
                          grade_col: str | None = None) -> dict[str, dict[str, float]]:
    """query -> {item: grade}. Without a grade column every listed pair has grade 1.
    Rows with grade <= 0 (TREC-style judged non-relevant) are dropped."""
    rel: dict[str, dict[str, float]] = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        need = {query_col, item_col} | ({grade_col} if grade_col else set())
        if not need <= set(reader.fieldnames or []):
            raise OutputError(f"{path.name}: relevance needs columns {sorted(need)}")
        for r in reader:
            g = float(r[grade_col]) if grade_col else 1.0
            rel[r[query_col]]  # a judged query stays in the population even if nothing is relevant
            if g > 0:
                rel[r[query_col]][r[item_col]] = max(g, rel[r[query_col]].get(r[item_col], 0.0))
    return dict(rel)


def read_relevance(path: Path, query_col: str, item_col: str, grade_col: str | None = None) -> dict[str, set[str]]:
    return {q: set(items) for q, items in read_graded_relevance(path, query_col, item_col, grade_col).items()}


def ndcg_at_k(ranking: dict[str, list[str]], relevance: dict[str, dict[str, float]], *, k: int,
              aggregation: str, empty_relevance_policy: str, gain: str,
              queries: list[str] | None = None) -> dict:
    """nDCG@k: DCG = sum gain(g_i) / log2(i + 1) over ranks i = 1..k.
    The ideal ranking uses ALL judged relevant items of the query (not only retrieved ones), cut at k.
    gain: linear = g, exponential = 2**g - 1. Unranked queries with relevance score 0."""
    if aggregation != "macro_by_query":
        raise OutputError("ndcg_at_k supports only macro_by_query aggregation")
    gf = {"linear": lambda g: g, "exponential": lambda g: 2 ** g - 1}.get(gain)
    if gf is None:
        raise OutputError(f"unsupported gain {gain!r}")
    population = sorted(set(queries) if queries is not None else set(ranking) | set(relevance))
    per_query, excluded_empty, unranked = {}, [], []
    for q in population:
        rel = relevance.get(q, {})
        if not rel:
            if empty_relevance_policy == "exclude_and_count":
                excluded_empty.append(q)
            else:
                per_query[q] = 0.0
            continue
        if q not in ranking:
            unranked.append(q)
        ranked = ranking.get(q, [])[:k]
        dcg = sum(gf(rel.get(item, 0.0)) / math.log2(i + 2) for i, item in enumerate(ranked))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum(gf(g) / math.log2(i + 2) for i, g in enumerate(ideal))
        per_query[q] = dcg / idcg
    value = sum(per_query.values()) / len(per_query) if per_query else None
    return {"value": value, "n_scored": len(per_query), "n_excluded_empty_relevance": len(excluded_empty),
            "n_unranked_with_relevance": len(unranked)}


def recall_at_k(ranking: dict[str, list[str]], relevance: dict[str, set[str]], *, k: int,
                aggregation: str, empty_relevance_policy: str,
                queries: list[str] | None = None) -> dict:
    """Recall@k with every choice explicit.

    Population: `queries` if given, else every query in the ranking or the relevance file.
    A query with relevant items but no ranking scores 0 and is counted.
    """
    population = sorted(set(queries) if queries is not None else set(ranking) | set(relevance))
    per_query: dict[str, float] = {}
    excluded_empty, unranked = [], []
    hits_total = relevant_total = 0
    for q in population:
        rel = relevance.get(q, set())
        if not rel:
            if empty_relevance_policy == "exclude_and_count":
                excluded_empty.append(q)
                continue
            per_query[q] = 0.0
            continue
        ranked = ranking.get(q)
        if ranked is None:
            unranked.append(q)
            ranked = []
        hits = len(set(ranked[:k]) & rel)
        per_query[q] = hits / len(rel)
        hits_total += hits
        relevant_total += len(rel)
    if aggregation == "macro_by_query":
        value = sum(per_query.values()) / len(per_query) if per_query else None
    elif aggregation == "micro":
        value = hits_total / relevant_total if relevant_total else None
    else:
        raise OutputError(f"unsupported aggregation {aggregation!r}")
    return {
        "value": value,
        "n_scored": len(per_query),
        "n_excluded_empty_relevance": len(excluded_empty),
        "n_unranked_with_relevance": len(unranked),
    }


def compare_rankings(a: dict[str, list[str]], b: dict[str, list[str]], k: int | None = None) -> dict:
    """Compare two rankings query by query (top-k if k is given)."""
    qs = sorted(set(a) | set(b))
    changed, jacc = 0, []
    only_one = 0
    for q in qs:
        if q not in a or q not in b:
            only_one += 1
            changed += 1
            continue
        la, lb = (a[q][:k], b[q][:k]) if k else (a[q], b[q])
        if la != lb:
            changed += 1
        sa, sb = set(la), set(lb)
        jacc.append(len(sa & sb) / len(sa | sb) if (sa or sb) else 1.0)
    return {
        "unit": "query",
        "n_units": len(qs),
        "n_changed": changed,
        "n_present_in_one_only": only_one,
        "mean_topk_jaccard": (sum(jacc) / len(jacc)) if jacc else None,
        "top_k": k,
    }


def compare_predictions(a: dict[str, str], b: dict[str, str]) -> dict:
    ids = sorted(set(a) | set(b))
    changed = sum(1 for i in ids if a.get(i) != b.get(i))
    return {"unit": "row", "n_units": len(ids), "n_changed": changed,
            "n_present_in_one_only": sum(1 for i in ids if (i in a) != (i in b))}


def read_output(path: Path, fmt: str):
    if fmt == "ranking_csv":
        return read_ranking(path)
    if fmt == "predictions_csv":
        return read_predictions(path)
    raise OutputError(f"cannot compare outputs of format {fmt!r}")


def compare_outputs(a, b, fmt: str, k: int | None = None) -> dict:
    if fmt == "ranking_csv":
        return compare_rankings(a, b, k)
    return compare_predictions(a, b)
