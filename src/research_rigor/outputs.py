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


PAIR_COMPARISON_VERSION = 1  # Includes unordered sample identities as well as the score.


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


def csv_rows(path: Path, required: set[str]):
    """Yield (line_no, row) with every cell whitespace-trimmed. A row with more or fewer fields than
    the header is an error with its line number, never a crash or a silently shortened row."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in reader.fieldnames or []]
        if "" in header or len(set(header)) != len(header):
            raise OutputError(f"{path.name}:1: the header has an empty or repeated column name, so a column "
                              "reference would be ambiguous")
        reader.fieldnames = header
        missing = set(required) - set(header)
        if missing:
            raise OutputError(f"{path.name}: needs columns {sorted(required)}; missing {sorted(missing)}")
        for r in reader:
            if None in r or None in r.values():
                raise OutputError(f"{path.name}:{reader.line_num}: the row has a different number of fields "
                                  "than the header")
            yield reader.line_num, {k: v.strip() for k, v in r.items()}


def _unique(path: Path, pairs, what: str) -> dict[str, str]:
    """ids are compared after trimming, so ' b' and 'b' are the same id: a second one is an error."""
    out: dict[str, str] = {}
    for line_no, key, value in pairs:
        if not key:
            raise OutputError(f"{path.name}:{line_no}: empty {what} id")
        if key in out:
            raise OutputError(f"{path.name}:{line_no}: a {what} id appears twice (after trimming spaces)")
        out[key] = value
    return out


def read_predictions(path: Path) -> dict[str, str]:
    """predictions_csv: columns id, prediction. Values compared as trimmed strings."""
    return _unique(path, ((ln, r["id"], r["prediction"]) for ln, r in csv_rows(path, {"id", "prediction"})),
                   "prediction")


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
    if fmt == "pair_scores_csv":
        # Orientation does not matter, but attaching a score to different samples does.
        return {p: (tuple(sorted((a, b))), s) for p, (a, b, s) in read_pair_scores(path).items()}
    raise OutputError(f"cannot compare outputs of format {fmt!r}")


def compare_outputs(a, b, fmt: str, k: int | None = None) -> dict:
    if fmt == "ranking_csv":
        return compare_rankings(a, b, k)
    return compare_predictions(a, b)


def read_targets(path: Path, id_col: str, target_col: str) -> dict[str, str]:
    """id -> target value (whitespace-trimmed strings). The target file defines the evaluation population."""
    return _unique(path, ((ln, r[id_col], r[target_col]) for ln, r in csv_rows(path, {id_col, target_col})),
                   "target")


def _aligned(predictions: dict[str, str], targets: dict[str, str], missing_policy: str):
    """Join by id, never by row position. Extra prediction ids are an error: they are outside the
    declared evaluation population. Missing ones follow missing_policy ('error' or 'count_as_wrong')."""
    preds = predictions  # already trimmed and collision-checked by read_predictions
    extra = set(preds) - set(targets)
    if extra:
        raise OutputError(f"{len(extra)} prediction ids are not in the target file (outside the evaluation population)")
    missing = [i for i in targets if i not in preds]
    if missing and missing_policy != "count_as_wrong":
        raise OutputError(f"{len(missing)} target ids have no prediction (missing_prediction_policy: error)")
    return [(targets[i], preds.get(i)) for i in sorted(targets)], len(missing)


CLASSIFICATION_METRICS = {"accuracy", "precision", "recall", "f1"}
REGRESSION_METRICS = {"mae", "rmse"}


def classification_metric(predictions: dict[str, str], targets: dict[str, str], *, metric: str,
                          missing_prediction_policy: str, average: str | None = None,
                          positive_class: str | None = None, classes: list[str] | None = None,
                          zero_division: float | None = None) -> dict:
    """Single-label classification. A missing prediction (count_as_wrong) matches no class.
    precision/recall/f1: average 'binary' (positive_class only), 'macro' (unweighted mean over the
    declared classes) or 'micro' (pooled counts). zero_division is the value of 0/0."""
    pairs, n_missing = _aligned(predictions, targets, missing_prediction_policy)
    if not pairs:
        raise OutputError("the target file is empty")
    if classes is not None:
        vocab = {str(c) for c in classes}
        bad = {v for pair in pairs for v in pair if v is not None} - vocab
        if bad:
            raise OutputError(f"{len(bad)} target or prediction values are not in the declared classes")
    base = {"n_scored": len(pairs), "n_missing_predictions": n_missing}
    if metric == "accuracy":
        return {"value": sum(t == p for t, p in pairs) / len(pairs), **base}
    if metric not in CLASSIFICATION_METRICS:
        raise OutputError(f"unsupported classification metric {metric!r}")

    def ratio(a, b):
        return a / b if b else float(zero_division)

    def counts(c):
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        return tp, fp, fn

    def score(tp, fp, fn):
        p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
        # F1 from counts (2tp / (2tp+fp+fn)) so 0/0 follows zero_division too
        return {"precision": p, "recall": r, "f1": ratio(2 * tp, 2 * tp + fp + fn)}[metric]

    if average == "binary":
        return {"value": score(*counts(str(positive_class))), **base}
    if average == "macro":
        per = [score(*counts(str(c))) for c in classes]
        return {"value": sum(per) / len(per), **base}
    if average == "micro":
        tot = [sum(x) for x in zip(*(counts(str(c)) for c in classes))]
        return {"value": score(*tot), **base}
    raise OutputError(f"unsupported average {average!r}")


def regression_metric(predictions: dict[str, str], targets: dict[str, str], *, metric: str) -> dict:
    """MAE or RMSE over every target id; every value must be a finite number."""
    pairs, _ = _aligned(predictions, targets, "error")
    try:
        errs = [float(p) - float(t) for t, p in pairs]
    except ValueError:
        raise OutputError("a target or prediction value is not a number") from None
    if not errs or not all(math.isfinite(e) for e in errs):
        raise OutputError("regression values must be finite numbers, and the target file must not be empty")
    if metric == "mae":
        value = sum(abs(e) for e in errs) / len(errs)
    elif metric == "rmse":
        value = math.sqrt(sum(e * e for e in errs) / len(errs))
    else:
        raise OutputError(f"unsupported regression metric {metric!r}")
    return {"value": value, "n_scored": len(errs), "n_missing_predictions": 0}


VERIFICATION_METRICS = {"fmr_at_threshold", "fnmr_at_threshold"}


def read_pair_scores(path: Path) -> dict[str, tuple[str, str, str]]:
    """pair_scores_csv: columns pair_id, sample_a, sample_b, score. pair_id -> (a, b, score). An empty score
    means the comparison failed (e.g. no template). Self-comparisons and a repeated pair of samples are errors."""
    return _pairs(path, ((ln, r["pair_id"], r["sample_a"], r["sample_b"], r["score"])
                         for ln, r in csv_rows(path, {"pair_id", "sample_a", "sample_b", "score"})))


def _pairs(path: Path, rows) -> dict[str, tuple[str, str, str]]:
    """Rules shared by score files and ground truth: unique non-empty pair ids, two non-empty samples,
    no self-comparison, and no two rows comparing the same two samples (in either order)."""
    seen: dict[frozenset, int] = {}
    out: dict[str, tuple[str, str, str]] = {}
    for ln, pid, a, b, value in rows:
        if not pid or pid in out:
            raise OutputError(f"{path.name}:{ln}: empty or repeated pair id")
        if not a or not b:
            raise OutputError(f"{path.name}:{ln}: a pair has an empty sample id")
        if a == b:
            raise OutputError(f"{path.name}:{ln}: a sample is compared with itself")
        key = frozenset((a, b))
        if key in seen:
            raise OutputError(f"{path.name}:{ln}: the same two samples are compared again (first on line {seen[key]})")
        seen[key] = ln
        out[pid] = (a, b, value)
    return out


def read_pair_truth(path: Path, pairs: dict) -> dict[str, tuple[str, str, str]]:
    """pair_id -> (sample_a, sample_b, relation) from the ground-truth file. It defines the pair population."""
    pc, ac, bc, rc = pairs["pair_col"], pairs["sample_a_col"], pairs["sample_b_col"], pairs["relation_col"]
    return _pairs(path, ((ln, r[pc], r[ac], r[bc], r[rc]) for ln, r in csv_rows(path, {pc, ac, bc, rc})))


def verification_rate(scores: dict[str, tuple[str, str, str]], truth: dict[str, tuple[str, str, str]], *,
                      metric: str, genuine: str, impostor: str, threshold: float, score_direction: str,
                      missing_score_policy: str) -> dict:
    """FMR = impostor pairs accepted / impostor pairs; FNMR = genuine pairs rejected / genuine pairs.
    Accepted: score >= threshold (higher_is_match) or score <= threshold (lower_is_match).
    A missing or failed score is a rejection under 'count_as_rejected' (it can't produce a false match,
    but it is a false non-match), and an error under 'error'. Every truth pair is in the population."""
    if not math.isfinite(threshold):
        raise OutputError("the threshold is not a finite number")
    extra = set(scores) - set(truth)
    if extra:
        raise OutputError(f"{len(extra)} scored pair ids are not in the ground-truth pairs")
    mismatched = [p for p in scores if {scores[p][0], scores[p][1]} != {truth[p][0], truth[p][1]}]
    if mismatched:
        raise OutputError(f"{len(mismatched)} scored pairs name different samples than the ground truth")
    bad = {rel for _, _, rel in truth.values()} - {genuine, impostor}
    if bad:
        raise OutputError(f"{len(bad)} relation values are neither the genuine nor the impostor value")
    accepted, n_failed = {}, 0
    for p in truth:
        raw = scores[p][2] if p in scores else ""
        if raw == "":
            if missing_score_policy != "count_as_rejected":
                raise OutputError(f"a pair has no score (missing_score_policy: error)")
            n_failed += 1
            accepted[p] = False
            continue
        try:
            s = float(raw)
        except ValueError:
            raise OutputError("a score is not a number") from None
        if not math.isfinite(s):
            raise OutputError("a score is not finite")
        accepted[p] = s >= threshold if score_direction == "higher_is_match" else s <= threshold
    want = impostor if metric == "fmr_at_threshold" else genuine
    group = [p for p, (_, _, rel) in truth.items() if rel == want]
    if not group:
        raise OutputError(f"no {'impostor' if want == impostor else 'genuine'} pairs in the ground truth")
    errors = sum(accepted[p] for p in group) if want == impostor else sum(not accepted[p] for p in group)
    return {"value": errors / len(group), "n_scored": len(group), "n_failed_or_missing": n_failed}
