"""Render a check result as Markdown.

Order follows the reader's needs: question, qualified outcome, violations,
claims (with their qualification next to the number), other gaps, coverage,
limits. No absolute paths, raw rows or raw ids are printed.
"""
from __future__ import annotations

from . import __version__

NOT_COVERED = [
    "whether the split matches the scientific question (declare and review it; `rigor scan` checks overlap only)",
    "whether each allowed feature is available at prediction time",
    "whether baselines are fair and tuned",
    "statistical uncertainty of the reported numbers",
    "anything outside the declared inputs, pipeline command and probed columns",
]
ICON = {"pass": "PASS", "finding": "VIOLATION", "inconclusive": "INCONCLUSIVE", "not_run": "NOT RUN",
        "stale": "STALE", "error": "ERROR", "not_applicable": "N/A"}


def _esc(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(res: dict) -> str:
    L: list[str] = []
    add = L.append
    add(f"# Research Rigor report: {_esc(res.get('experiment_id'))}")
    add("")
    add(f"**Question:** {_esc(res.get('question'))}")
    add("")
    add(f"**Outcome: {res['outcome']}.**")
    violations = [f for f in res["findings"] if f["status"] == "finding"]
    gaps = [f for f in res["findings"] if f["status"] not in ("finding", "pass")]
    if violations:
        add(f"{len(violations)} violation(s) found; the results below should not be reported as they stand.")
    elif gaps:
        add(f"No violation found, but {len(gaps)} required check(s) lack sufficient evidence.")
    add("")
    add(f"Analysis intent: {res.get('analysis_intent')} · final outcomes seen before the plan: "
        f"{res.get('prior_exposure')} · pipeline scope: {res.get('pipeline_scope')}")
    if res.get("pipeline_scope") == "inference_only":
        add("")
        add("**Scope limit:** probes re-ran only scoring (inference_only). Use of any input during "
            "training, feature selection or tuning was not checked.")
    add("")
    add("These are automated checks of declared requirements. Manual review findings (for example the "
        "failure-mode hypothesis table) are separate and are not included in this outcome.")
    add("")

    if violations:
        add("## Violations")
        add("")
        for f in violations:
            add(f"- **{f['rule']} · {_esc(f['subject'])}**: {_esc(f['observation'])}")
            if f.get("action"):
                add(f"  - Next action: {_esc(f['action'])}")
        add("")

    claim_findings = {f["subject"]: f for f in res["findings"] if f["rule"] == "CLAIM-BINDING"}
    if res.get("claims"):
        add("## Claims")
        add("")
        add("| Claim | Reported | Binding | Qualification |")
        add("|---|---|---|---|")
        for c in res["claims"]:
            f = claim_findings.get(f"claim {c.get('id')}", {})
            qual = ("experiment has violations above; do not report this number as a valid result"
                    if violations else ("evidence incomplete" if gaps else "none within declared scope"))
            add(f"| {_esc(c.get('statement') or c.get('id'))} | {_esc(c.get('value'))} | "
                f"{ICON.get(f.get('status'), '?')}: {_esc(f.get('observation', ''))} | {qual} |")
        add("")

    if gaps:
        add("## Missing or inconclusive evidence")
        add("")
        for f in gaps:
            add(f"- **{ICON[f['status']]} · {f['rule']} · {_esc(f['subject'])}**: {_esc(f['observation'])}")
            if f.get("action"):
                add(f"  - Next action: {_esc(f['action'])}")
        add("")

    passes = [f for f in res["findings"] if f["status"] == "pass"]
    add("## Coverage")
    add("")
    add("| Status | Count |")
    add("|---|---|")
    for status, n in sorted(res.get("counts", {}).items()):
        add(f"| {ICON.get(status, status)} | {n} |")
    add("")
    if passes:
        add("Passed:")
        for f in passes:
            add(f"- {f['rule']} · {_esc(f['subject'])}: {_esc(f['observation'])}")
        add("")
    add("Not covered by this report:")
    for item in NOT_COVERED:
        add(f"- {item}")
    add("")

    limits = sorted({lim for f in res["findings"] for lim in f.get("limits") or []})
    if limits:
        add("## Limits of these checks")
        add("")
        for lim in limits:
            add(f"- {_esc(lim)}")
        add("")
    add("---")
    add(f"research-rigor {__version__} · contract digest `{res['contract_digest'][:12]}` · "
        "local evidence: checks expose mistakes; they cannot prove files were not edited by their author.")
    return "\n".join(L) + "\n"
