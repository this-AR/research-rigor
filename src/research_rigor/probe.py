"""Input-dependence probes: does the pipeline's output depend on a given input column?

Result is one of:
  dependence_detected      outputs changed when only the probed column changed
  no_dependence_observed   no change under these interventions, AND a positive
                           control showed interventions reach the program
  inconclusive             anything else (failed or nondeterministic runs,
                           ineffective interventions, no working positive control)

A negative result is bounded evidence, never proof of non-use.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from . import outputs as O
from .contract import Contract
from .runs import execute, load_run, output_path, rigor_dir
from .util import atomic_write_json, new_id, now_iso, read_json

SUBSTITUTE = "rigor-probe-substitute"
LIMITS = [
    "Covers only this pipeline command, these input files and these interventions.",
    "Unchanged outputs do not prove the column is never read: it may matter only for "
    "inputs or code paths these data do not exercise.",
    "Copies of the same information in other columns or files are not perturbed unless probed too.",
    "The program runs unsandboxed; the probe cannot see which files it actually opened.",
]
PROJECT_WORKDIR_LIMIT = ("The pipeline ran in the project folder: caches built before the probe and only "
                         "read during it are invisible. Set pipeline.workdir to \"isolated\" to exclude them.")


class ProbeError(Exception):
    pass


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _is_numeric(values: list[str]) -> bool:
    try:
        for v in values:
            if v != "":
                float(v)
        return True
    except ValueError:
        return False


def intervene(rows: list[dict[str, str]], column: str, how: str, seed: int) -> tuple[list[dict[str, str]], int]:
    """Return modified copies of rows and how many rows actually changed.

    permute:  each row receives the value of another row (a cyclic shift along a
              seeded random order), so distribution and schema are preserved.
    constant: every value replaced by one neutral value of the same type.
    Row order, row ids and every other column are untouched.
    """
    new = [dict(r) for r in rows]
    values = [r[column] for r in rows]
    n = len(rows)
    if how == "permute":
        order = list(range(n))
        random.Random(seed).shuffle(order)
        for pos, i in enumerate(order):
            new[i][column] = values[order[(pos + 1) % n]] if n > 1 else values[i]
    elif how == "constant":
        if _is_numeric(values):
            nums = sorted(float(v) for v in values if v != "")
            fill = repr(nums[len(nums) // 2]) if nums else "0"
        else:
            fill = SUBSTITUTE
        for r in new:
            r[column] = fill
    else:
        raise ProbeError(f"unknown intervention {how!r}")
    changed = sum(1 for a, b in zip(rows, new) if a[column] != b[column])
    return new, changed


def _split(ref: str) -> tuple[str, str]:
    if "." not in ref:
        raise ProbeError(f"use 'input_id.column', got {ref!r}")
    return tuple(ref.split(".", 1))  # type: ignore[return-value]


def _numeric_leaves(doc: Any, prefix: str = "") -> dict[str, float]:
    out = {}
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.update(_numeric_leaves(v, f"{prefix}/{k}"))
    elif isinstance(doc, (int, float)) and not isinstance(doc, bool):
        out[prefix] = float(doc)
    return out


def _metric_diffs(root: Path, contract: Contract, base: dict, other: dict) -> dict[str, list[float]]:
    """Secondary observation: numeric differences in JSON outputs."""
    diffs = {}
    for o in (contract.data.get("pipeline") or {}).get("outputs", []):
        if o.get("format") != "json":
            continue
        pa, pb = output_path(root, base, o["id"]), output_path(root, other, o["id"])
        if not pa or not pb:
            continue
        la, lb = _numeric_leaves(read_json(pa)), _numeric_leaves(read_json(pb))
        for key in sorted(set(la) & set(lb)):
            if la[key] != lb[key]:
                diffs[f"{o['id']}{key}"] = [la[key], lb[key]]
    return diffs


def run_probe(contract: Contract, refs: list[str], output_id: str, *, repeats: int = 2,
              interventions: tuple[str, ...] = ("permute", "constant"), control_ref: str | None = None,
              seed: int = 0) -> dict[str, Any]:
    root = contract.root
    out_decl = contract.pipeline_output(output_id)
    if out_decl is None or out_decl.get("format") not in ("ranking_csv", "predictions_csv", "pair_scores_csv"):
        raise ProbeError("probe needs a declared ranking_csv, predictions_csv or pair_scores_csv output to compare")
    fmt = out_decl["format"]
    pol = contract.data.get("information_policy") or {}
    by_input: dict[str, list[str]] = {}
    for ref in refs:
        iid, col = _split(ref)
        if contract.input(iid) is None:
            raise ProbeError(f"unknown input {iid!r}")
        by_input.setdefault(iid, []).append(col)
    if control_ref is None:  # an allowed column in the same file as the first probed column
        first_input = _split(refs[0])[0]
        candidates = [r for r in pol.get("model_inputs", []) if _split(r)[0] == first_input]
        control_ref = candidates[0] if candidates else None

    for iid, cols in list(by_input.items()) + ([(_split(control_ref)[0], [_split(control_ref)[1]])]
                                                if control_ref else []):
        if contract.input(iid) is None:
            raise ProbeError(f"unknown input {iid!r}")
        header, _ = _read_csv(contract.input_path(iid))
        for col in cols:
            if col not in header:
                raise ProbeError(f"column {col!r} not in input {iid!r}; nothing was run")

    probe_id = new_id("probe")
    pdir = rigor_dir(root) / "probes" / probe_id
    reasons: list[str] = []
    record: dict[str, Any] = {
        "probe_id": probe_id, "created": now_iso(), "contract_digest": contract.digest,
        "experiment_id": contract.data.get("experiment_id"),
        "refs": refs, "declared_forbidden": [r for r in refs if r in (pol.get("forbidden_model_inputs") or [])],
        "output": output_id, "format": fmt,
        "pipeline_scope": (contract.data.get("pipeline") or {}).get("scope", "undeclared"),
        "limits": LIMITS + ([] if (contract.data.get("pipeline") or {}).get("workdir") == "isolated"
                            else [PROJECT_WORKDIR_LIMIT]),
    }
    if fmt == "pair_scores_csv":
        record["pair_comparison_version"] = O.PAIR_COMPARISON_VERSION

    # 1. Unmodified baselines: they must complete and agree with each other.
    baselines = [execute(contract, label="base") for _ in range(max(1, repeats))]
    record["baseline_runs"] = [m["run_id"] for m in baselines]
    if any(m["status"] != "complete" for m in baselines):
        reasons.append("a baseline run did not complete")
        return _finish(pdir, record, "inconclusive", reasons)
    base_out = [O.read_output(output_path(root, m, output_id), fmt) for m in baselines]
    for other in base_out[1:]:
        cmp = O.compare_outputs(base_out[0], other, fmt)
        if cmp["n_changed"]:
            record["baseline_variation"] = cmp
            reasons.append("unmodified runs disagree with each other (nondeterministic pipeline); "
                           "paired-seed comparison is not supported in this version")
            return _finish(pdir, record, "inconclusive", reasons)
    if repeats < 2:
        reasons.append("only one baseline run: nondeterminism was not ruled out")
    # JSON values that already differ between unmodified runs (timings, timestamps) are
    # noise: they can neither show dependence nor serve as a positive control.
    noisy: set[str] = set()
    for m in baselines[1:]:
        noisy |= set(_metric_diffs(root, contract, baselines[0], m))
    record["noisy_json_keys"] = sorted(noisy)

    def perturbed_run(cols_by_input: dict[str, list[str]], how: str, tag: str) -> dict[str, Any]:
        overrides, changed_rows = {}, {}
        for iid, cols in cols_by_input.items():
            src = contract.input_path(iid)
            header, rows = _read_csv(src)
            for col in cols:
                if col not in header:
                    raise ProbeError(f"column {col!r} not in input {iid!r}")
                rows, n = intervene(rows, col, how, seed)
                changed_rows[f"{iid}.{col}"] = n
            dst = pdir / tag / iid / src.name  # per-input folder: same-named files cannot collide
            _write_csv(dst, header, rows)
            overrides[iid] = dst
        entry: dict[str, Any] = {"intervention": how, "rows_changed": changed_rows}
        if not all(changed_rows.values()):
            entry["status"] = "ineffective"
            entry["note"] = "the intervention changed no rows for at least one column (values identical?)"
            return entry
        m = execute(contract, overrides=overrides, label=f"probe-{how}", parent=probe_id)
        entry["run_id"] = m["run_id"]
        if m["status"] != "complete":
            entry["status"] = "run_incomplete"
            entry["note"] = "; ".join(m["incomplete_reasons"])
            return entry
        out = O.read_output(output_path(root, m, output_id), fmt)
        entry["comparison"] = O.compare_outputs(base_out[0], out, fmt)
        entry["metric_diffs"] = {k: v for k, v in _metric_diffs(root, contract, baselines[0], m).items()
                                 if k not in noisy}
        entry["status"] = "changed" if entry["comparison"]["n_changed"] else "unchanged"
        return entry

    # 2. Interventions on the probed columns (jointly, so copies across columns are covered together).
    results = [perturbed_run(by_input, how, f"probe-{how}") for how in interventions]
    record["interventions"] = results

    if any(r["status"] == "changed" for r in results):
        return _finish(pdir, record, "dependence_detected", reasons)

    # 3. Positive control: we must see that the intervention reached the program.
    #    Either another declared output changed under the same intervention (e.g. the
    #    metrics changed when labels were perturbed), or perturbing an allowed column
    #    changed the compared output.
    # Without two baselines we cannot tell noise from effect, so this control needs repeats >= 2.
    reached = [r["intervention"] for r in results if r.get("metric_diffs")] if len(baselines) > 1 else []
    if reached:
        moved = sorted({k for r in results for k in (r.get("metric_diffs") or {})})
        record["positive_control"] = {"kind": "other_output_changed", "interventions": reached,
                                      "changed_keys": moved, "status": "changed"}
    elif control_ref is None:
        reasons.append("no allowed column in the same input to use as a positive control")
    else:
        ci, cc = _split(control_ref)
        ctrl = perturbed_run({ci: [cc]}, "permute", "control-permute")
        ctrl["column"] = control_ref
        record["positive_control"] = ctrl
        if ctrl["status"] != "changed":
            reasons.append(f"positive control on {control_ref} did not change the output "
                           f"({ctrl['status']}); the intervention may not reach the program "
                           "(e.g. a hard-coded input path)")
    for r in results:
        if r["status"] != "unchanged":
            reasons.append(f"intervention {r['intervention']}: {r['status']}")
    # A program that writes state outside its output folder can read it back on the
    # next run (a cache), so unchanged outputs may just be stale state.
    probe_runs = baselines + [load_run(root, r["run_id"]) for r in results if r.get("run_id")]
    writers = sorted({w for m in probe_runs if m for w in m.get("side_writes", [])})
    if writers:
        record["side_writes"] = writers
        reasons.append("the pipeline wrote files outside its output folder ("
                       + ", ".join(writers[:3]) + ("..." if len(writers) > 3 else "")
                       + "); a cache could hide input use. Write all state under {out}, "
                       "or clear caches, then re-probe")
    if any(m and m.get("side_write_scan_truncated") for m in probe_runs):
        reasons.append("the project has too many files to scan for side writes")
    result = "no_dependence_observed" if not reasons else "inconclusive"
    return _finish(pdir, record, result, reasons)


def _finish(pdir: Path, record: dict, result: str, reasons: list[str]) -> dict:
    record["result"] = result
    record["reasons"] = reasons
    atomic_write_json(pdir / "probe.json", record)
    return record


def list_probes(root: Path) -> list[dict]:
    base = rigor_dir(root) / "probes"
    if not base.is_dir():
        return []
    found = [read_json(p) for p in base.glob("*/probe.json")]
    return sorted(found, key=lambda r: r.get("created", ""))
