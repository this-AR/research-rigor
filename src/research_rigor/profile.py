"""Data-first profile of one CSV: what the data actually contains before any modeling.

Exact (loads the file once into memory), no model fitting. With --label it also
flags columns whose value almost determines the label: candidates for a proxy or
post-outcome leak. That part reads outcomes, so run it on development data only.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROXY_PURITY = 0.98  # share of rows whose label is the majority label of their column-value group


def profile(path: Path, *, id_col: str | None = None, label: str | None = None) -> dict[str, Any]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    for col in (id_col, label):
        if col and col not in header:
            raise ValueError(f"column {col!r} not in {path.name}")
    n = len(rows)
    content_cols = [c for c in header if c != id_col]
    row_keys = Counter(tuple(r[c].strip() for c in content_cols) for r in rows)
    out: dict[str, Any] = {
        "file": path.name, "rows": n, "columns": len(header),
        "duplicate_rows": sum(k - 1 for k in row_keys.values() if k > 1),
        "duplicate_ids": (sum(k - 1 for k in Counter(r[id_col] for r in rows).values() if k > 1)
                          if id_col else None),
        "column_notes": [], "proxy_candidates": [],
    }
    if label:
        feats = [c for c in content_cols if c != label]
        groups: dict[tuple, set] = defaultdict(set)
        for r in rows:
            groups[tuple(r[c].strip() for c in feats)].add(r[label])
        out["identical_features_different_label"] = sum(1 for v in groups.values() if len(v) > 1)
        out["label_distribution"] = dict(Counter(r[label] for r in rows).most_common(10))
    for c in header:
        vals = [r[c].strip() for r in rows]
        missing = sum(1 for v in vals if v == "")
        uniq = len(set(vals))
        note = {"column": c, "missing_share": round(missing / n, 4) if n else 0, "distinct": uniq}
        if uniq <= 1:
            note["flag"] = "constant"
        elif uniq == n and c != id_col:
            note["flag"] = "all values distinct: review whether this is an identifier or a measurement"
        elif n and missing / n > 0.5:
            note["flag"] = "mostly missing"
        out["column_notes"].append(note)
        if label and c not in (label, id_col) and 1 < uniq < n:
            by_val: dict[str, Counter] = defaultdict(Counter)
            for r in rows:
                by_val[r[c].strip()][r[label]] += 1
            # Only values seen at least twice: a value that occurs once is trivially "pure",
            # so near-unique columns (serials, timestamps) would otherwise look like perfect proxies.
            repeated = [cnt for cnt in by_val.values() if sum(cnt.values()) >= 2]
            covered = sum(sum(cnt.values()) for cnt in repeated)
            if covered < 0.5 * n:
                continue
            purity = sum(cnt.most_common(1)[0][1] for cnt in repeated) / covered
            base = Counter(r[label] for r in rows).most_common(1)[0][1] / n
            if purity >= PROXY_PURITY and purity > base:
                out["proxy_candidates"].append({"column": c, "label_purity": round(purity, 4),
                                                "majority_baseline": round(base, 4)})
    out["limits"] = [
        "Proxy detection is univariate and exact-value based: combinations of columns, near-copies "
        "and continuous transforms of the label are not detected.",
        "A high-purity column can be legitimate; whether it is available at prediction time is a "
        "question about the declared setup, not about the data.",
        "Uses the label: run it on development data only.",
    ]
    return out
