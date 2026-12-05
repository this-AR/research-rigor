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

from . import outputs as O
from .claims import check_claim, load_claims
from .contract import Contract, validate
from .manifest import check_manifests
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


def model_outputs(contract: Contract) -> list[str]:
    """Outputs whose dependence matters: the rankings behind required metrics, else every
    ranking/prediction output. A probe of some other output (a diagnostic) covers nothing."""
    pipe_outs = {o.get("id"): o.get("format") for o in (contract.data.get("pipeline") or {}).get("outputs", [])}
    keys = ("ranking_output", "predictions_output", "scores_output")
    used = [ro[k] for ro in contract.data.get("required_outputs") or [] for k in keys if ro.get(k)]
    outs = used or [oid for oid, fmt in pipe_outs.items()
                    if fmt in ("ranking_csv", "predictions_csv", "pair_scores_csv")]
    return list(dict.fromkeys(outs))


def label_refs(contract: Contract, iid: str) -> list[str]:
    """Label-bearing columns of an evaluation input: from the relevance definitions that read it,
    plus any listed in information_policy.label_columns. Unknown -> [] (inconclusive)."""
    refs = [r for r in (contract.data.get("information_policy") or {}).get("label_columns") or []
            if r.split(".", 1)[0] == iid]
    for ro in contract.data.get("required_outputs") or []:
        rel = ro.get("relevance") or {}
        if rel.get("input") == iid:
            # grades are labels too: a ranker can read them without reading the item IDs
            refs += [f"{iid}.{rel[k]}" for k in ("item_col", "grade_col") if rel.get(k)]
        for src, col in (("target", "target_col"), ("pairs", "relation_col")):
            tg = ro.get(src) if isinstance(ro.get(src), dict) else {}
            if tg.get("input") == iid and tg.get(col):
                refs.append(f"{iid}.{tg[col]}")
    return list(dict.fromkeys(refs))


def _probe_finding(contract: Contract, ref: str, output_id: str, *, rule: str = "INPUT-USE") -> dict:
    relevant = [p for p in list_probes(contract.root) if ref in p.get("refs", []) and p.get("output") == output_id]
    result = _probe_status(contract, ref, relevant, ref, output_id)
    result["rule"] = rule
    result["subject"] = f"{ref} -> {output_id}"
    if rule == "LABEL-USE" and result["status"] == "finding":
        result["action"] = (f"{ref} holds evaluation labels: the model's outputs must not depend on it. "
                            "Find where the pipeline reads it before producing outputs.")
    return result


def _probe_status(contract: Contract, ref: str, relevant: list, hint: str, output_id: str) -> dict:
    root = contract.root
    if not (contract.data.get("pipeline") or {}).get("argv"):
        return _finding("INPUT-USE", ref, "not_run",
                        "no pipeline is declared, so input use cannot be probed",
                        action="declare pipeline.argv and run `rigor probe`")
    if not relevant:
        return _finding("INPUT-USE", ref, "not_run", f"{ref} must not influence model outputs, "
                        f"but no probe has compared output {output_id} while changing it",
                        action=f"run `rigor probe --column {hint} --output {output_id}`")
    p = relevant[-1]  # most recent
    ev = {"probe": p["probe_id"], "result": p["result"], "probed": p.get("refs")}
    joint = [r for r in p.get("refs", []) if r != ref]
    joint_note = (f" (probed jointly with {', '.join(joint)}; which one the pipeline reads was not "
                  "separated)") if joint and p["result"] == "dependence_detected" else ""
    if p.get("contract_digest") != contract.digest:
        return _finding("INPUT-USE", ref, "stale", "the contract changed after the latest probe",
                        action="re-run the probe", evidence=ev)
    if ((contract.pipeline_output(output_id) or {}).get("format") == "pair_scores_csv"
            and p.get("pair_comparison_version") != O.PAIR_COMPARISON_VERSION):
        return _finding("INPUT-USE", ref, "stale",
                        "the recorded pair-score probe did not use the current sample-identity comparison",
                        action="re-run the pair-score probe to compare sample identities and scores", evidence=ev)
    # Every run the conclusion rests on must still exist and match its record:
    # baselines, interventions and the positive control alike.
    run_ids = list(p.get("baseline_runs", []))
    run_ids += [i["run_id"] for i in p.get("interventions", []) if i.get("run_id")]
    if (p.get("positive_control") or {}).get("run_id"):
        run_ids.append(p["positive_control"]["run_id"])
    for run_id in run_ids:
        run = load_run(root, run_id)
        why = staleness(contract, run) if run else [f"run {run_id} is missing"]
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
        scope = (contract.data.get("pipeline") or {}).get("scope", "full_procedure")
        scope_note = ("; scope inference_only: only scoring was re-run, so use of this input during "
                      "training was not checked") if scope == "inference_only" else ""
        return _finding("INPUT-USE", ref, "pass",
                        f"no change in the compared output under {len(p.get('interventions', []))} "
                        f"interventions; positive control: {how}{scope_note}",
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
    outs = model_outputs(contract)
    for ref in pol.get("forbidden_model_inputs") or []:
        for oid in outs:
            findings.append(_probe_finding(contract, ref, oid))
    # Label obligations come from every place labels are declared, not only evaluation_inputs:
    # a metric's relevance or target names its label file whether or not that list repeats it.
    eval_ids = list(pol.get("evaluation_inputs") or [])
    eval_ids += [r.split(".", 1)[0] for r in pol.get("label_columns") or [] if isinstance(r, str) and "." in r]
    for ro in contract.data.get("required_outputs") or []:
        for src in (ro.get("relevance"), ro.get("target"), ro.get("pairs")):
            if isinstance(src, dict) and src.get("input"):
                eval_ids.append(src["input"])
    for iid in dict.fromkeys(eval_ids):
        refs = label_refs(contract, iid)
        if not refs:
            findings.append(_finding("LABEL-USE", iid, "inconclusive",
                                     f"which column of {iid} holds the labels is not declared, so label "
                                     "use cannot be probed", action="declare it via required_outputs[]."
                                     "relevance, required_outputs[].target or information_policy.label_columns"))
        for ref in refs:
            for oid in outs:
                findings.append(_probe_finding(contract, ref, oid, rule="LABEL-USE"))

    findings += check_manifests(contract)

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
        "pipeline_scope": (contract.data.get("pipeline") or {}).get("scope", "full_procedure"),
        "outcome": outcome,
        "exit_code": EXIT[outcome],
        "counts": counts,
        "findings": findings,
        "claims": claims,
    }
