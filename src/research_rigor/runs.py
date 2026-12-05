"""Capture an explicitly authorized pipeline run as evidence.

A run is accepted only from its own fresh output directory, with a zero exit
code and every declared output present. Anything else is recorded as
`incomplete`; a plausible-looking metrics file from a failed run never counts.

Limits (also printed in reports): the command runs with the caller's
privileges and is not sandboxed. The manifest records what was passed to the
program; it cannot prove which files the program actually opened.
"""
from __future__ import annotations

import os
import shutil
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .contract import Contract
from .manifest import asset_digest, manifests
from .outputs import OutputError
from .util import atomic_write_json, new_id, now_iso, read_json, sha256_file, sha256_path

PLACEHOLDER = re.compile(r"\{(input:[A-Za-z0-9_\-]+|dep:[^}]+|out|python)\}")
TAIL = 4000


class RunError(Exception):
    pass


def rigor_dir(root: Path) -> Path:
    return root / ".rigor"


def resolve_argv(argv: list[str], input_paths: dict[str, Path], out_dir: Path,
                 deps: dict[str, Path] | None = None) -> list[str]:
    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key == "out":
            return str(out_dir)
        if key == "python":
            return sys.executable
        if key.startswith("dep:"):
            if key[4:] not in (deps or {}):
                raise RunError(f"argv references {key[4:]!r}, which is not in pipeline.dependencies")
            return str(deps[key[4:]])
        iid = key.split(":", 1)[1]
        if iid not in input_paths:
            raise RunError(f"argv references unknown input {iid!r}")
        return str(input_paths[iid])

    resolved = [PLACEHOLDER.sub(sub, tok) for tok in argv]
    leftover = [t for t in resolved if re.search(r"\{[a-z]+(:[^}]*)?\}", t)]
    if leftover:
        raise RunError(f"unrecognized placeholder in argv: {leftover}")
    return resolved


SKIP_DIRS = {".rigor", ".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
SNAPSHOT_LIMIT = 50_000


def snapshot(root: Path) -> tuple[dict[str, tuple[int, int]], bool]:
    """(path -> (size, mtime_ns)) for project files, skipping tool/VCS folders. Bool: truncated."""
    state: dict[str, tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            state[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
            if len(state) >= SNAPSHOT_LIMIT:
                return state, True
    return state, False


def side_writes(before: dict, after: dict) -> list[str]:
    return sorted(p for p, sig in after.items() if before.get(p) != sig)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def execute(contract: Contract, *, overrides: dict[str, Path] | None = None,
            label: str = "run", parent: str | None = None) -> dict[str, Any]:
    """Run the contract's pipeline once. `overrides` swaps input files (used by probes)."""
    pipe = contract.data.get("pipeline")
    if not pipe or not pipe.get("argv"):
        raise RunError("contract has no pipeline.argv; nothing to run")
    root = contract.root
    run_id = new_id(label)
    run_dir = rigor_dir(root) / "runs" / run_id
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=False)  # fresh directory, never reused

    overrides = overrides or {}
    input_paths: dict[str, Path] = {}
    input_records = []
    for item in contract.data.get("inputs", []):
        iid = item["id"]
        path = Path(overrides.get(iid, contract.input_path(iid))).resolve()
        input_paths[iid] = path
        input_records.append({
            "id": iid,
            "path": _rel(path, root),
            "overridden": iid in overrides,
            "sha256": sha256_file(path) if path.exists() else None,
        })

    code_records = []
    for rel in pipe.get("code", []):
        p = (root / rel)
        code_records.append({"path": rel, "sha256": sha256_path(p) if p.exists() else None})

    # Files the run depends on but does not copy (model checkpoints, embeddings...), and the files
    # a manifest lists: hashing only the CSV of paths would not notice changed images or weights.
    dep_paths = {rel: (root / rel).resolve() for rel in pipe.get("dependencies") or []}
    dep_records = [{"path": rel, "sha256": sha256_path(p) if p.exists() else None} for rel, p in dep_paths.items()]
    try:
        asset_records = [asset_digest(contract, m, input_paths[m["input"]])
                         for m in manifests(contract) if m.get("asset_col")]
    except (OutputError, OSError, KeyError) as e:
        raise RunError(f"cannot read a sample manifest: {e}") from None

    # isolated: run in a fresh folder holding only the declared code, so files the
    # program left in the project earlier (caches, stale outputs) are out of reach.
    workdir = root
    if pipe.get("workdir") == "isolated":
        workdir = run_dir / "work"
        workdir.mkdir()
        for rel in pipe.get("code", []):
            src = root / rel
            if src.is_dir():
                shutil.copytree(src, workdir / rel)
            elif src.is_file():
                (workdir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, workdir / rel)
    argv = resolve_argv(pipe["argv"], input_paths, out_dir, dep_paths)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (pipe.get("env") or {}).items()})
    timeout = float(pipe.get("timeout_s", 600))

    if os.environ.get("RIGOR_ECHO", "1") != "0":
        print("rigor: executing " + " ".join(repr(a) for a in argv), file=sys.stderr)
    before, truncated = snapshot(root)
    started = now_iso()
    reasons: list[str] = []
    exit_code = None
    stdout = stderr = ""
    try:
        proc = subprocess.run(argv, cwd=workdir, env=env, shell=False, capture_output=True,
                              text=True, timeout=timeout, encoding="utf-8", errors="replace")
        exit_code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        if exit_code != 0:
            reasons.append(f"exit code {exit_code}")
    except subprocess.TimeoutExpired:
        reasons.append(f"timed out after {timeout:g}s")
    except OSError as e:
        reasons.append(f"could not start: {e}")
    finished = now_iso()
    after, truncated_after = snapshot(root)
    written = side_writes(before, after)

    outputs = []
    for o in pipe.get("outputs", []):
        p = (out_dir / o["path"]).resolve()
        if not p.is_relative_to(out_dir.resolve()):
            reasons.append(f"output {o['id']} path escapes the run's output folder")
            outputs.append({"id": o["id"], "path": o["path"], "format": o.get("format"), "sha256": None})
            continue
        ok = p.is_file()
        if not ok:
            reasons.append(f"missing output {o['id']} ({o['path']})")
        outputs.append({"id": o["id"], "path": _rel(p, root), "format": o.get("format"),
                        "sha256": sha256_file(p) if ok else None})

    (run_dir / "stdout.txt").write_text(stdout[-TAIL:], encoding="utf-8")
    (run_dir / "stderr.txt").write_text(stderr[-TAIL:], encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "parent": parent,
        "status": "complete" if not reasons else "incomplete",
        "incomplete_reasons": reasons,
        "contract_digest": contract.digest,
        "experiment_id": contract.data.get("experiment_id"),
        "argv_template": pipe["argv"],
        "inputs": input_records,
        "code": code_records,
        "dependencies": dep_records,
        "assets": asset_records,
        "env_overrides": sorted((pipe.get("env") or {}).keys()),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "exit_code": exit_code,
        "started": started,
        "finished": finished,
        "outputs": outputs,
        # Files the program created or changed outside its own output folder (caches, logs...).
        "workdir": "isolated" if workdir != root else "project",
        "side_writes": written[:20],
        "side_write_count": len(written),
        "side_write_scan_truncated": truncated or truncated_after,
    }
    atomic_write_json(run_dir / "manifest.json", manifest)  # written last: its presence marks a finalized run
    return manifest


def load_run(root: Path, run_id: str) -> dict[str, Any] | None:
    path = rigor_dir(root) / "runs" / run_id / "manifest.json"
    return read_json(path) if path.is_file() else None


def output_path(root: Path, manifest: dict, output_id: str) -> Path | None:
    for o in manifest.get("outputs", []):
        if o["id"] == output_id and o.get("sha256"):
            return root / o["path"]
    return None


def staleness(contract: Contract, manifest: dict) -> list[str]:
    """Reasons a recorded run no longer describes the current experiment."""
    root, why = contract.root, []
    if manifest.get("contract_digest") != contract.digest:
        why.append("contract changed since the run")
    for rec in manifest.get("inputs", []):
        p = root / rec["path"]
        cur = sha256_file(p) if p.exists() else None
        if cur != rec.get("sha256"):
            why.append(f"{'modified probe copy of ' if rec.get('overridden') else ''}input {rec['id']} "
                       "changed or is missing since the run")
    for rec in manifest.get("code", []):
        p = root / rec["path"]
        cur = sha256_path(p) if p.exists() else None
        if cur != rec.get("sha256"):
            why.append(f"code {rec['path']} changed since the run")
    for rec in manifest.get("dependencies", []):
        p = root / rec["path"]
        if (sha256_path(p) if p.exists() else None) != rec.get("sha256"):
            why.append(f"dependency {rec['path']} changed since the run")
    by_input = {m["input"]: m for m in manifests(contract) if m.get("asset_col")}
    for rec in manifest.get("assets", []):
        m = by_input.get(rec["manifest"])
        try:  # re-read the manifest file this run actually received, not the contract's current one
            cur = asset_digest(contract, m, root / rec["manifest_path"])["sha256"] if m else None
        except (OutputError, OSError, KeyError):
            cur = None
        if cur != rec["sha256"]:
            why.append(f"asset files listed in manifest {rec['manifest']} changed since the run")
    for o in manifest.get("outputs", []):
        if o.get("sha256"):
            p = root / o["path"]
            if not p.exists() or sha256_file(p) != o["sha256"]:
                why.append(f"output {o['id']} was modified after the run")
    return why
