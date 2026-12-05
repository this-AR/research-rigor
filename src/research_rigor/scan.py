"""Structural split checks. No model is fitted and no label relationship is computed.

Exact over every row (no sampling): the first file's keys are held as 16-byte
digests in memory, then the second file is streamed. Memory grows with the
first file's row count (roughly 100 bytes per row).

Observations ("17 groups occur in both files") are separated from judgments:
whether an overlap is a problem depends on the declared task, for example a
biometric gallery and probe set may share identities by design.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Iterable

from .util import now_iso, sha256_file

WITNESSES = 5


def _norm(v: str) -> str:
    return v.strip()


def _key(values: Iterable[str]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for v in values:
        h.update(_norm(v).encode("utf-8"))
        h.update(b"\x1f")
    return h.digest()


def _reader(path: Path):
    f = open(path, newline="", encoding="utf-8")
    return f, csv.DictReader(f)


def scan(first: Path, second: Path, *, id_col: str | None = None, group_col: str | None = None,
         exclude: list[str] | None = None, labels: tuple[str, str] = ("train", "test")) -> dict[str, Any]:
    exclude = set(exclude or [])
    f1, r1 = _reader(first)
    f2, r2 = _reader(second)
    try:
        h1, h2 = list(r1.fieldnames or []), list(r2.fieldnames or [])
        problems = []
        for col in filter(None, [id_col, group_col]):
            for name, hdr in ((labels[0], h1), (labels[1], h2)):
                if col not in hdr:
                    problems.append(f"column {col!r} missing from {name} file")
        if problems:
            raise ValueError("; ".join(problems))
        content_cols = [c for c in h1 if c in h2 and c not in exclude and c != id_col]
        schema_diff = sorted(set(h1) ^ set(h2))

        ids1, groups1, rows1 = set(), set(), set()
        n1 = dup_within_1 = 0
        for row in r1:
            n1 += 1
            if id_col:
                ids1.add(_key([row[id_col]]))
            if group_col:
                groups1.add(_key([row[group_col]]))
            k = _key(row[c] for c in content_cols)
            if k in rows1:
                dup_within_1 += 1
            rows1.add(k)

        n2 = id_overlap = row_overlap = 0
        groups_shared: set[bytes] = set()
        witnesses: dict[str, list[str]] = {"id": [], "row": [], "group": []}
        for line, row in enumerate(r2, start=2):
            n2 += 1
            if id_col and _key([row[id_col]]) in ids1:
                id_overlap += 1
                if len(witnesses["id"]) < WITNESSES:
                    witnesses["id"].append(f"{labels[1]} line {line}")
            if _key(row[c] for c in content_cols) in rows1:
                row_overlap += 1
                if len(witnesses["row"]) < WITNESSES:
                    witnesses["row"].append(f"{labels[1]} line {line}")
            if group_col:
                g = _key([row[group_col]])
                if g in groups1:
                    if g not in groups_shared and len(witnesses["group"]) < WITNESSES:
                        witnesses["group"].append(f"{labels[1]} line {line}")
                    groups_shared.add(g)
    finally:
        f1.close()
        f2.close()

    observations = [
        {"check": "id_overlap", "applicable": bool(id_col), "count": id_overlap if id_col else None,
         "unit": f"{labels[1]} rows whose {id_col} also occurs in {labels[0]}" if id_col else None},
        {"check": "exact_row_overlap", "applicable": bool(content_cols),
         "count": row_overlap if content_cols else None,
         "unit": f"{labels[1]} rows identical to a {labels[0]} row on {len(content_cols)} shared columns "
                 f"(excluding id and {sorted(exclude) or 'nothing'})"},
        {"check": "group_overlap", "applicable": bool(group_col),
         "count": len(groups_shared) if group_col else None,
         "unit": f"distinct {group_col} values present in both files" if group_col else None},
        {"check": "duplicates_within_first", "applicable": bool(content_cols),
         "count": dup_within_1 if content_cols else None,
         "unit": f"repeated rows inside {labels[0]}"},
    ]
    return {
        "created": now_iso(),
        "files": {labels[0]: {"rows": n1, "sha256": sha256_file(first)},
                  labels[1]: {"rows": n2, "sha256": sha256_file(second)}},
        "coverage": "exact: every row of both files (whitespace-trimmed values)",
        "schema_differences": schema_diff,
        "observations": observations,
        "judgment_needed": [
            "Whether an overlap invalidates the result depends on the declared task: e.g. unseen-subject "
            "evaluation forbids group overlap, while a biometric gallery/probe design may require it.",
        ],
        "witnesses_private": witnesses,  # line numbers only; never copied into shared reports
    }
