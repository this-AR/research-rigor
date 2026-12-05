"""Role-aware sample manifests: which samples play which role, what they derive from, and which files they are.

An overlap between roles is an observation, not a violation: it becomes a finding only when a declared
`disjoint` rule names those roles. Messages cite counts and line numbers, never raw ids.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .contract import Contract
from .outputs import OutputError, csv_rows
from .util import sha256_file


def file_hash(p: Path) -> str | None:
    """Always the current bytes: no cache keyed on size or mtime, which can stay the same when content changes.
    shortcut: rehashes every listed file on every check; add a per-check snapshot if large image sets get slow."""
    try:
        return sha256_file(p) if p.is_file() else None
    except OSError:
        return None


def manifests(contract: Contract) -> list[dict]:
    return [m for m in contract.data.get("manifests") or [] if isinstance(m, dict)]


def read_rows(contract: Contract, m: dict, path: Path | None = None) -> list[tuple[int, dict[str, str]]]:
    cols = {m[k] for k in ("sample_id", "role", "parent_col", "asset_col", "asset_sha256_col") if m.get(k)}
    cols |= {r["column"] for r in m.get("disjoint") or [] if r.get("column")}
    return list(csv_rows(path or contract.input_path(m["input"]), cols))


def asset_path(contract: Contract, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else contract.root / p


def asset_digest(contract: Contract, m: dict, manifest_path: Path) -> dict[str, Any]:
    """One digest over every asset listed in the manifest file the run actually received (a probe's modified
    copy, if overridden); a missing file is part of the digest. Recorded with each run so that changed
    images make it stale."""
    h, missing, n = hashlib.sha256(), 0, 0
    h.update(f"{m['asset_col']}\n".encode("utf-8"))
    for _, r in read_rows(contract, m, manifest_path):
        rel = r.get(m["asset_col"], "")
        fh = file_hash(asset_path(contract, rel)) if rel else None
        missing += fh is None
        n += 1
        h.update(f"{rel}\0{fh}\n".encode("utf-8"))
    return {"manifest": m["input"], "manifest_path": _rel(manifest_path, contract.root), "sha256": h.hexdigest(),
            "n_assets": n, "n_missing": missing}


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


def _f(rule, subject, status, observation, *, severity=None, action="", evidence=None, limits=None):
    return {"rule": rule, "subject": subject, "status": status, "severity": severity,
            "observation": observation, "action": action, "evidence": evidence or {}, "limits": limits or []}


def _lines(xs: list[int]) -> str:
    xs = sorted(xs)
    return f"line {xs[0]}" if len(xs) == 1 else f"lines {', '.join(map(str, xs[:3]))}{', ...' if len(xs) > 3 else ''}"


def check_manifest(contract: Contract, m: dict) -> list[dict]:
    iid, sid, rcol = m["input"], m["sample_id"], m["role"]
    roles = set(m.get("roles") or [])
    rows = read_rows(contract, m)
    out: list[dict] = []
    subj = f"manifest {iid}"

    seen: dict[str, int] = {}
    dup = [ln for ln, r in rows if r[sid] and (r[sid] in seen or seen.setdefault(r[sid], ln) != ln)]
    blank = [ln for ln, r in rows if not r[sid]]
    if dup or blank:
        out.append(_f("MANIFEST", subj, "finding", f"sample ids must be unique and non-empty: {len(dup)} repeated, "
                      f"{len(blank)} empty ({_lines(dup + blank)})", severity="high",
                      action="give every sample one stable id"))
    unknown = [ln for ln, r in rows if r[rcol] not in roles]
    if unknown:
        out.append(_f("MANIFEST", subj, "finding", f"{len(unknown)} rows have a role not in the declared roles "
                      f"({_lines(unknown)})", severity="high", action="fix the role values or declare the role"))

    # Lineage: the root ancestor of each sample (itself when it has no parent).
    parent = {r[sid]: r.get(m["parent_col"], "") for _, r in rows} if m.get("parent_col") else {}
    root_of: dict[str, str] = {}
    cyclic: set[str] = set()
    for s in parent:
        chain, cur = [s], s
        while parent.get(cur):
            cur = parent[cur]
            if cur in chain:
                cyclic.add(s)
                break
            chain.append(cur)
        root_of[s] = cur
    if cyclic:
        out.append(_f("MANIFEST", subj, "finding", f"{len(cyclic)} samples have a cyclic parent chain",
                      severity="high", action="fix parent ids so every chain ends at an original sample"))

    by_role: dict[str, list[tuple[int, dict]]] = {}
    for ln, r in rows:
        by_role.setdefault(r[rcol], []).append((ln, r))

    hashes: dict[int, str | None] = {}
    if m.get("asset_col"):
        acol, hcol = m["asset_col"], m.get("asset_sha256_col")
        missing, mismatch = [], []
        for ln, r in rows:
            fh = file_hash(asset_path(contract, r[acol])) if r[acol] else None
            hashes[ln] = fh
            if fh is None:
                missing.append(ln)
            elif hcol and r.get(hcol, "").lower() != fh:
                mismatch.append(ln)
        if missing:
            out.append(_f("ASSET", subj, "finding", f"{len(missing)} of {len(rows)} listed asset files are missing or "
                          f"unreadable ({_lines(missing)}); they cannot silently leave the population",
                          severity="medium", action="restore the files, or remove the rows and disclose it"))
        if mismatch:
            out.append(_f("ASSET", subj, "finding", f"{len(mismatch)} asset files no longer match the hash recorded "
                          f"in the manifest ({_lines(mismatch)})", severity="high",
                          action="find out why the files changed; regenerate the manifest only if the change is intended"))
        if not missing and not mismatch:
            out.append(_f("ASSET", subj, "pass", f"all {len(rows)} asset files exist"
                          + (" and match their recorded hashes" if hcol else "")))

    for k, rule in enumerate(m.get("disjoint") or []):
        rs = rule.get("roles") or []
        how = "lineage" if rule.get("lineage") else rule.get("column")
        rsubj = f"{subj}: {' / '.join(rs)} disjoint by {how}"
        def key(r):
            return root_of.get(r[sid], r[sid]) if rule.get("lineage") else r.get(rule["column"], "")
        empty = [ln for role in rs for ln, r in by_role.get(role, []) if not key(r)]
        if empty:
            out.append(_f("SPLIT", rsubj, "inconclusive", f"{len(empty)} rows in these roles have no {how} value "
                          f"({_lines(empty)}), so their overlap cannot be checked",
                          action=f"fill in {how} for every sample"))
            continue
        shared_lines, n_shared, dup_lines = [], 0, []
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                va = {key(r) for _, r in by_role.get(a, [])}
                both = va & {key(r) for _, r in by_role.get(b, [])}
                n_shared += len(both)
                shared_lines += [ln for role in (a, b) for ln, r in by_role.get(role, []) if key(r) in both]
                if hashes:
                    ha = {hashes[ln] for ln, _ in by_role.get(a, []) if hashes.get(ln)}
                    dup_lines += [ln for ln, _ in by_role.get(b, []) if hashes.get(ln) in ha]
        if n_shared:
            out.append(_f("SPLIT", rsubj, "finding", f"{n_shared} {'original samples' if rule.get('lineage') else how + ' values'} occur in more than one of these roles "
                          f"({len(shared_lines)} rows, {_lines(shared_lines)}), but the contract declares them disjoint",
                          severity="high", action="re-split by this unit, or correct the declared claim"))
        if dup_lines:
            out.append(_f("SPLIT", f"{rsubj} (asset bytes)", "finding", f"{len(dup_lines)} assets are byte-identical "
                          f"to an asset in another of these roles ({_lines(dup_lines)})", severity="high",
                          action="remove the copies from one role"))
        if not n_shared and not dup_lines:
            counts = ", ".join(f"{role}: {len(by_role.get(role, []))}" for role in rs)
            out.append(_f("SPLIT", rsubj, "pass", f"no {how} value is shared between these roles ({counts} rows)"
                          + ("; no byte-identical assets across them" if hashes else ""),
                          limits=["Exact matching only: resized, re-encoded or paraphrased copies and near-duplicates "
                                  "are not detected unless the manifest links them through parent ids."]))
    return out


def check_manifests(contract: Contract) -> list[dict]:
    out = []
    for m in manifests(contract):
        try:
            out += check_manifest(contract, m)
        except (OSError, KeyError, UnicodeDecodeError, OutputError) as e:
            out.append(_f("MANIFEST", f"manifest {m.get('input')}", "error", f"could not read the manifest: {e}"))
    return out
