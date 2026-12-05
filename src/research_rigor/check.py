"""Compose contract validation, input-use probes and claim bindings into one verdict.

`check` never executes project code and never touches the network: it reads the
contract and recorded evidence, re-hashes files, and recomputes cheap metrics.

Outcome                                   exit code
  requirements satisfied within scope       0
  requirements not satisfied                1
  (usage / runtime error)                   2
  insufficient evidence to determine        3
"""
from __future__ import annotations

from typing import Any

from .claims import check_claim, load_claims
from .contract import Contract, validate
from .probe import list_probes
from .runs import load_run, staleness

SATISFIED = "requirements satisfied within declared scope"
NOT_SATISFIED = "requirements not satisfied"
INSUFFICIENT = "insufficient evidence to determine"
EXIT = {SATISFIED: 0, NOT_SATISFIED: 1, INSUFFICIENT: 3}
BLOCKING = {"inconclusive", "not_run", "stale", "error"}


def _finding(rule, subject, status, observation, *, severity=None, action="", evidence=None, limits=None):
    return {"rule": rule, "subject": subject, "status": status, "severity": severity,
            "observation": observation, "action": action, "evidence": evidence or {},
            "limits": limits or []}


def _probe_finding(contract: Contract, ref: str, *, whole_input: bool = False) -> dict:
    """INPUT-USE for a forbidden column, or LABEL-USE for an evaluation input (any column probed)."""
    root = contract.root
    rule = "LABEL-USE" if whole_input else "INPUT-USE"
    covers = (lambda p: any(r.split(".", 1)[0] == ref for r in p.get("refs", []))) if whole_input \
        else (lambda p: ref in p.get("refs", []))
    relevant = [p for p in list_probes(root) if covers(p)]
    hint = f"{ref}.<column>" if whole_input else ref
    result = _probe_status(contract, ref, relevant, hint)
    result["rule"] = rule
    if whole_input and result["status"] == "finding":
        result["action"] = (f"{ref} holds evaluation labels: the model's outputs must not depend on it. "
                            "Find where the pipeline reads it before producing outputs.")
    return result


def _probe_status(contract: Contract, ref: str, relevant: list, hint: str) -> dict:
    root = contract.root
    if not (contract.data.get("pipeline") or {}).get("argv"):
        return _finding("INPUT-USE", ref, "not_run",
                        "no pipeline is declared, so input use cannot be probed",
                        action="declare pipeline.argv and run `rigor probe`")
    if not relevant:
        return _finding("INPUT-USE", ref, "not_run", f"{ref} must not influence model outputs, "
                        "but no probe has tested it", action=f"run `rigor probe --column {hint}`")
    p = relevant[-1]  # most recent
    ev = {"probe": p["probe_id"], "result": p["result"], "probed": p.get("refs")}
    joint = [r for r in p.get("refs", []) if r != ref]
    joint_note = (f" (probed jointly with {', '.join(joint)}; which one the pipeline reads was not "
                  "separated)") if joint and p["result"] == "dependence_detected" else ""
    if p.get("contract_digest") != contract.digest:
        return _finding("INPUT-USE", ref, "stale", "the contract changed after the latest probe",
                        action="re-run the probe", evidence=ev)
    for run_id in p.get("baseline_runs", []):
        run = load_run(root, run_id)
        why = staleness(contract, run) if run else ["baseline run missing"]
        if why:
            return _finding("INPUT-USE", ref, "stale", "probe evidence is out of date: " + "; ".join(why),
                            action="re-run the probe", evidence=ev)
    if p["result"] == "dependence_detected":
        changed = [i for i in p.get("interventions", []) if i.get("status") == "changed"]
        c = changed[0]["comparison"] if changed else {}
        unit = {"query": "queries", "row": "rows"}.get(c.get("unit"), "units")
        obs = (f"outputs changed when only {ref} changed: {c.get('n_changed')} of {c.get('n_units')} "
               f"{unit} differ ({changed[0]['intervention'] if changed else '?'} intervention){joint_note}")
        return _finding("INPUT-USE", ref, "finding", obs, severity="high",
                        action=f"the method is declared not to use {ref}: find where the pipeline reads it, "
                               "remove it, and re-run before reporting results",
                        evidence=ev, limits=p.get("limits"))
    if p["result"] == "no_dependence_observed":
        ctrl = p.get("positive_control") or {}
        how = (f"{', '.join(ctrl.get('changed_keys') or ['another declared output'])} changed, "
               "so the intervention reached the program"
               if ctrl.get("kind") == "other_output_changed"
               else f"perturbing the allowed column {ctrl.get('column')} did change the output")
        return _finding("INPUT-USE", ref, "pass",
                        f"no change in the compared output under {len(p.get('interventions', []))} "
                        f"interventions; positive control: {how}",
                        evidence=ev, limits=p.get("limits"))
    return _finding("INPUT-USE", ref, "inconclusive", "; ".join(p.get("reasons", [])) or "inconclusive",
                    action="see the probe record and resolve the listed reasons", evidence=ev,
                    limits=p.get("limits"))


def run_check(contract: Contract) -> dict[str, Any]:
    findings: list[dict] = []

    for prob in validate(contract):
        status = "finding" if prob.kind == "error" else "inconclusive"
        findings.append(_finding("CONTRACT", prob.path, status, prob.message,
                                 severity="high" if status == "finding" else None,
                                 action="fix the contract" if status == "finding" else "complete the contract"))

    pol = contract.data.get("information_policy") or {}
    for ref in pol.get("forbidden_model_inputs") or []:
        findings.append(_probe_finding(contract, ref))
    for iid in pol.get("evaluation_inputs") or []:
        findings.append(_probe_finding(contract, iid, whole_input=True))

    claims = load_claims(contract)
    for c in claims:
        findings.append(check_claim(contract, c))
    bound = {c.get("output") for c in claims}
    for ro in contract.data.get("required_outputs") or []:
        if ro.get("id") not in bound:
            findings.append(_finding("REQUIRED-OUTPUT", ro.get("id", "?"), "not_run",
                                     "no claim reports this required output",
                                     action="run the pipeline and bind a claim with `rigor claim`"))

    statuses = [f["status"] for f in findings]
    if "finding" in statuses:
        outcome = NOT_SATISFIED
    elif any(s in BLOCKING for s in statuses) or not findings:
        outcome = INSUFFICIENT
    else:
        outcome = SATISFIED
    counts: dict[str, int] = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    return {
        "experiment_id": contract.data.get("experiment_id"),
        "question": contract.data.get("question"),
        "analysis_intent": contract.data.get("analysis_intent"),
        "prior_exposure": (contract.data.get("prior_exposure") or {}).get("final_outcomes_seen"),
        "contract_digest": contract.digest,
        "outcome": outcome,
        "exit_code": EXIT[outcome],
        "counts": counts,
        "findings": findings,
        "claims": claims,
    }
