"""Command-line interface: `rigor <command>`.

Inspection commands (scan, check, report) never execute project code or use
the network. Execution commands (run, probe, demo) run code only when called.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .outputs import OutputError
from .probe import ProbeError
from .runs import RunError

DEFAULT_CONTRACT = "rigor/contract.json"


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


def cmd_demo(a) -> int:
    from .demo import run_demo
    summary = run_demo(Path(a.out))
    if a.json:
        _print_json(summary)
    else:
        print(f"Demo written to {a.out} (see SUMMARY.md)")
        for name, v in summary["variants"].items():
            print(f"  {name:6s} Recall@10={v['recall_at_10']}  abstract probe: {v['probe_abstract']}  "
                  f"-> {v['outcome']}")
    return 0


def cmd_init(a) -> int:
    from .contract import template
    from .util import atomic_write_json, atomic_write_text
    root = Path(a.root)
    path = root / DEFAULT_CONTRACT
    if path.exists():
        print(f"error: {path} already exists; not overwriting", file=sys.stderr)
        return 2
    atomic_write_json(path, template(a.experiment_id, a.question))
    notes = root / "rigor" / "notes.md"
    if not notes.exists():
        atomic_write_text(notes, "# Notes\n\nWhy the inputs, split and metrics were chosen.\n")
    print(f"wrote {path}; fill in the fields listed under 'unresolved', then run `rigor check`.")
    print("suggestion: add `.rigor/` to .gitignore (private run evidence); this tool does not edit it for you.")
    return 0


def cmd_scan(a) -> int:
    from .scan import scan
    from .util import atomic_write_json
    res = scan(Path(a.train), Path(a.test), id_col=a.id, group_col=a.group, exclude=a.exclude)
    if a.out:
        atomic_write_json(a.out, res)
    shown = {k: v for k, v in res.items() if k != "witnesses_private"}
    if a.json:
        _print_json(shown)
    else:
        print(f"coverage: {res['coverage']}")
        for o in res["observations"]:
            if o["applicable"]:
                print(f"  {o['check']}: {o['count']}  ({o['unit']})")
        if res["schema_differences"]:
            print(f"  columns in only one file: {res['schema_differences']}")
        print("note: " + res["judgment_needed"][0])
    return 0


def cmd_profile(a) -> int:
    from .profile import profile
    res = profile(Path(a.file), id_col=a.id, label=a.label)
    if a.json:
        _print_json(res)
        return 0
    print(f"{res['file']}: {res['rows']} rows, {res['columns']} columns; duplicate rows: {res['duplicate_rows']}"
          + (f"; duplicate ids: {res['duplicate_ids']}" if res["duplicate_ids"] is not None else ""))
    for n in res["column_notes"]:
        if "flag" in n:
            print(f"  {n['column']}: {n['flag']} (missing {n['missing_share']:.0%}, {n['distinct']} distinct)")
    if a.label:
        print(f"  rows with identical features but different labels: {res['identical_features_different_label']}")
        for p in res["proxy_candidates"]:
            print(f"  PROXY CANDIDATE {p['column']}: its value alone gives the label for {p['label_purity']:.1%} "
                  f"of rows (majority-class baseline {p['majority_baseline']:.1%}). Is it known at prediction time?")
    print("limits: " + " ".join(res["limits"]))
    return 0


def cmd_run(a) -> int:
    from .contract import load
    from .runs import execute
    m = execute(load(a.contract), label="main")
    _print_json(m) if a.json else print(f"{m['run_id']}: {m['status']} {m['incomplete_reasons'] or ''}")
    return 0 if m["status"] == "complete" else 1


def cmd_probe(a) -> int:
    from .contract import load
    from .probe import run_probe
    rec = run_probe(load(a.contract), a.column, a.output, repeats=a.repeats, control_ref=a.control, seed=a.seed)
    if a.json:
        _print_json(rec)
    else:
        print(f"{rec['probe_id']}: {rec['result']}")
        for r in rec.get("reasons", []):
            print(f"  - {r}")
    return {"no_dependence_observed": 0, "dependence_detected": 1}.get(rec["result"], 3)


def cmd_claim(a) -> int:
    from .claims import add_claim, check_claim
    from .contract import load
    key = a.key if a.key.startswith("/") else "/" + a.key
    if ":" in key or "Program Files" in key:
        print(f"error: key {a.key!r} looks like a file path. Git Bash rewrites arguments that start "
              "with '/'; pass the key without the leading slash (e.g. recall_at_10) or set "
              "MSYS_NO_PATHCONV=1", file=sys.stderr)
        return 2
    a.key = key
    c = load(a.contract)
    probe = check_claim(c, {"id": a.id, "output": a.output, "run_id": a.run, "artifact": a.artifact,
                            "key": key, "value": a.value, "decimals": a.decimals})
    obs = probe.get("observation", "")
    typo = ("does not define", "not found", "has no output", "does not exist")
    if probe["status"] == "finding" and any(t in obs for t in typo):
        print(f"error: {obs}", file=sys.stderr)  # a typo, not a research violation: record nothing
        return 2
    add_claim(c, {"id": a.id, "output": a.output, "run_id": a.run, "artifact": a.artifact,
                                 "key": a.key, "value": a.value, "decimals": a.decimals,
                                 "statement": a.statement})
    print(f"claim {a.id} recorded (replaces any earlier claim with this id); "
          f"binding now: {probe['status']}. `rigor check` re-verifies it")
    return 0


def cmd_check(a) -> int:
    from .check import run_check
    from .contract import load
    res = run_check(load(a.contract))
    if a.json:
        _print_json(res)
    else:
        from collections import Counter
        counts = Counter(f["status"] for f in res["findings"])
        print(f"{res['outcome']} (exit {res['exit_code']}); "
              + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
        for f in res["findings"]:
            if f["status"] != "pass":
                print(f"  [{f['status']}] {f['rule']} {f['subject']}: {f['observation']}")
    return res["exit_code"]


def cmd_report(a) -> int:
    from .check import run_check
    from .contract import load
    from .report import render_markdown
    from .util import atomic_write_text
    text = render_markdown(run_check(load(a.contract)))
    if a.out:
        atomic_write_text(a.out, text)
        print(f"wrote {a.out}")
    else:
        print(text)
    return 0  # a report was produced; its content says whether requirements were met


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rigor", description="Check that a research result matches its declared "
                                "inputs, its run and its reported claims.")
    p.add_argument("--version", action="version", version=f"research-rigor {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("demo", help="run the bundled title-only demo (executes bundled code)")
    s.add_argument("name", choices=["title-only"])
    s.add_argument("--out", required=True)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("init", help="create a draft contract that lists what is still unresolved")
    s.add_argument("--root", default=".")
    s.add_argument("--experiment-id", required=True)
    s.add_argument("--question", required=True)
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("scan", help="exact structural overlap between two CSV files (no model fitting)")
    s.add_argument("--train", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--id")
    s.add_argument("--group")
    s.add_argument("--exclude", nargs="*", default=[], help="columns ignored for row comparison (e.g. the target)")
    s.add_argument("--out", help="save the full result (includes private line-number witnesses)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("profile", help="data-first profile of one CSV: duplicates, missing, ID-like and "
                                       "constant columns, and (with --label) proxy-leak candidates")
    s.add_argument("file")
    s.add_argument("--id", help="row id column")
    s.add_argument("--label", help="outcome column; reads outcomes, so use development data only")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_profile)

    for name, func, helptext in (("run", cmd_run, "execute the declared pipeline once and record it"),
                                 ("probe", cmd_probe, "test whether outputs depend on an input column "
                                                      "(executes the pipeline several times)")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--contract", default=DEFAULT_CONTRACT, help="path to the contract (default rigor/contract.json)")
        s.add_argument("--json", action="store_true", help="print the full record as JSON")
        if name == "probe":
            s.add_argument("--column", action="append", required=True, help="input_id.column (repeatable)")
            s.add_argument("--output", required=True, help="pipeline output id to compare")
            s.add_argument("--repeats", type=int, default=2, help="unmodified baseline runs (default 2)")
            s.add_argument("--control", help="allowed column for the positive control (default: the first model input in the same file)")
            s.add_argument("--seed", type=int, default=0)
        s.set_defaults(func=func)

    s = sub.add_parser("claim", help="bind a reported number to a run, artifact and key")
    s.add_argument("--contract", default=DEFAULT_CONTRACT)
    s.add_argument("--id", required=True)
    s.add_argument("--output", required=True, help="required output id from the contract")
    s.add_argument("--run", required=True)
    s.add_argument("--artifact", required=True)
    s.add_argument("--key", required=True, help="key in the artifact, e.g. recall_at_10 or /nested/key")
    s.add_argument("--value", type=float, required=True)
    s.add_argument("--decimals", type=int, default=4)
    s.add_argument("--statement", default="", help="the sentence in the paper that reports this number")
    s.set_defaults(func=cmd_claim)

    for name, func in (("check", cmd_check), ("report", cmd_report)):
        s = sub.add_parser(name, help="verify recorded evidence (no execution)" if name == "check"
                           else "render the check result as Markdown")
        s.add_argument("--contract", default=DEFAULT_CONTRACT)
        if name == "check":
            s.add_argument("--json", action="store_true")
        else:
            s.add_argument("--out")
        s.set_defaults(func=func)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, RuntimeError, ProbeError, OutputError, RunError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
