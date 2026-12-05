"""Claims: a reported number with an address (run, artifact, key) and a meaning (a declared output).

A number that merely appears somewhere in the logs is never "verified": a claim
must name the run and key it came from, the run must be complete and current,
and for supported metrics the value is recomputed from the run's own outputs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import outputs as O
from .contract import Contract
from .runs import load_run, output_path, staleness
from .util import atomic_write_json, json_pointer, read_json


def claims_path(contract: Contract) -> Path:
    return contract.path.parent / "claims.json"


def load_claims(contract: Contract) -> list[dict]:
    p = claims_path(contract)
    return read_json(p).get("claims", []) if p.is_file() else []


def add_claim(contract: Contract, claim: dict) -> None:
    claims = [c for c in load_claims(contract) if c.get("id") != claim["id"]]
    claims.append(claim)
    atomic_write_json(claims_path(contract), {"claims": claims})


def recorded_tolerance(recorded: float, recorded_decimals: int | None = None) -> float:
    """How far the recorded value may sit from the recomputed one and still be the same metric.
    Strict (floating-point noise only) unless the contract declares that the pipeline rounds the metric
    to `recorded_decimals` places. Never derived from the claim's display decimals, nor from how the
    number happens to be spelled in the artifact (1.0000 parses to 1.0)."""
    if recorded_decimals is not None:
        return 0.5 * 10 ** -recorded_decimals + 1e-12
    return max(1e-9, 1e-9 * abs(float(recorded)))


def _round_eq(a: float, b: float, decimals: int) -> bool:
    return round(a, decimals) == round(b, decimals)


def check_claim(contract: Contract, claim: dict) -> dict[str, Any]:
    """Return a finding dict for one claim."""
    root = contract.root
    cid = claim.get("id", "?")
    f: dict[str, Any] = {"rule": "CLAIM-BINDING", "subject": f"claim {cid}", "evidence": {},
                         "limits": ["Checks that the number is the recorded output of a complete, current run "
                                    "under the declared definition; cannot authenticate logs the author could edit."]}

    def done(status: str, observation: str, action: str = "", severity: str = "high") -> dict:
        f.update(status=status, observation=observation, action=action,
                 severity=severity if status == "finding" else None)
        return f

    ro = contract.required_output(claim.get("output", ""))
    if ro is None:
        return done("finding", f"claim names output {claim.get('output')!r}, which the contract does not define",
                    "bind the claim to a declared required output")
    for field in ("run_id", "artifact", "key", "value"):
        if field not in claim:
            return done("finding", f"claim has no {field!r}; an unbound number cannot be checked",
                        "record run_id, artifact, key and value for this claim")
    run = load_run(root, claim["run_id"])
    if run is None:
        return done("finding", f"run {claim['run_id']} not found", "re-run and rebind the claim")
    f["evidence"]["run"] = claim["run_id"]
    if run.get("status") != "complete":
        return done("finding", "the claimed value comes from an incomplete run: "
                    + "; ".join(run.get("incomplete_reasons", [])), "fix the run and rebind")
    if run.get("parent"):
        return done("finding", "the claimed value comes from a probe run with modified inputs",
                    "bind claims to an unmodified run")
    stale = staleness(contract, run)
    if stale:
        f["evidence"]["stale_because"] = stale
        return done("stale", "the run no longer matches the current experiment: " + "; ".join(stale),
                    "re-run the pipeline and rebind the claim")
    art = output_path(root, run, claim["artifact"])
    if art is None:
        return done("finding", f"run has no output {claim['artifact']!r}")
    try:
        recorded = json_pointer(read_json(art), claim["key"])
    except KeyError:
        return done("finding", f"key {claim['key']} does not exist in {claim['artifact']}",
                    "point the claim at the key the run actually wrote")
    except ValueError:
        return done("finding", f"{claim['artifact']} is not valid JSON")
    if not isinstance(recorded, (int, float)) or isinstance(recorded, bool):
        return done("finding", f"{claim['key']} is not a number")
    try:
        reported_ok = math.isfinite(float(claim["value"]))
    except (TypeError, ValueError):
        reported_ok = False
    nonfinite = not (math.isfinite(recorded) and reported_ok)  # rejected below, after recomputation is recorded
    decimals = int(claim.get("decimals", 4))
    if not 0 <= decimals <= 12:
        return done("finding", f"decimals must be between 0 and 12, got {decimals}")
    f["evidence"].update(artifact=claim["artifact"], key=claim["key"], recorded=recorded,
                         reported=claim["value"], decimals=decimals)
    if not _round_eq(float(claim["value"]), float(recorded), decimals):
        # Diagnose the usual cause: the reported number is a different key of the same artifact.
        from .probe import _numeric_leaves
        others = [k for k, v in _numeric_leaves(read_json(art)).items()
                  if k != claim["key"] and _round_eq(float(claim["value"]), v, decimals)]
        hint = f"; the reported value matches {', '.join(others)} in the same artifact" if others else ""
        return done("finding", f"reported {claim['value']} but {claim['key']} of the run is {recorded}{hint}",
                    f"report {round(recorded, decimals)} for {claim['key']}, or label the number by "
                    "the metric it actually is")

    # Metric identity: recompute supported metrics from the run's own outputs.
    if ro.get("metric") in ("recall_at_k", "ndcg_at_k"):
        try:
            rank_path = output_path(root, run, ro["ranking_output"])
            rel = ro["relevance"]
            rel_rec = next(i for i in run["inputs"] if i["id"] == rel["input"])
            graded = O.read_graded_relevance(root / rel_rec["path"], rel.get("query_col", "query_id"),
                                             rel.get("item_col", "item_id"), rel.get("grade_col"))
            common = dict(k=ro["k"], aggregation=ro["aggregation"],
                          empty_relevance_policy=ro["empty_relevance_policy"])
            pop = ro.get("query_population")  # optional explicit population, independent of the outputs
            if pop:
                pop_rec = next(i for i in run["inputs"] if i["id"] == pop["input"])
                common["queries"] = O.read_column(root / pop_rec["path"], pop["column"])
            if ro["metric"] == "recall_at_k":
                res = O.recall_at_k(O.read_ranking(rank_path), {q: set(v) for q, v in graded.items()}, **common)
            else:
                res = O.ndcg_at_k(O.read_ranking(rank_path), graded, gain=ro["gain"], **common)
        except (KeyError, StopIteration, O.OutputError, TypeError) as e:
            return done("inconclusive", f"could not recompute {ro['metric']}: {e}",
                        "complete the output definition in the contract", None)
        f["evidence"]["recomputed"] = res
        if nonfinite:
            return done("finding", f"{claim['key']} or the reported value is not a finite number (NaN or infinity); "
                        f"recomputed from the outputs it is {res['value']}", "find why the metric computation failed")
        if res["value"] is None or not math.isfinite(res["value"]):
            return done("inconclusive", f"recomputed {ro['metric']} is undefined for these outputs",
                        "check the population and the outputs", None)
        tol = recorded_tolerance(recorded, ro.get("recorded_decimals"))
        f["evidence"]["identity_tolerance"] = tol
        if res["value"] is None or abs(res["value"] - float(recorded)) > tol:
            return done("finding",
                        f"the run recorded {recorded}, but {ro['metric']} (k={ro['k']}, {ro['aggregation']}, "
                        f"{ro['empty_relevance_policy']}) recomputed from its outputs is {res['value']}: "
                        "the reported number is not the declared metric",
                        "fix the metric code or the declared definition")
        return done("pass", f"{claim['value']} is {ro['metric']}@{ro['k']} of run {claim['run_id']}, "
                    "recomputed from its outputs")
    if ro.get("metric") in O.VERIFICATION_METRICS:
        try:
            pr = ro["pairs"]
            pr_rec = next(i for i in run["inputs"] if i["id"] == pr["input"])
            res = O.verification_rate(
                O.read_pair_scores(output_path(root, run, ro["scores_output"])),
                O.read_pair_truth(root / pr_rec["path"], pr), metric=ro["metric"],
                genuine=str(pr["genuine"]), impostor=str(pr["impostor"]), threshold=float(ro["threshold"]),
                score_direction=ro["score_direction"], missing_score_policy=ro["missing_score_policy"])
        except (KeyError, StopIteration, O.OutputError, TypeError, ValueError) as e:
            return done("inconclusive", f"could not recompute {ro['metric']}: {e}",
                        "complete the output definition in the contract, or fix the outputs", None)
        f["evidence"]["recomputed"] = res
        if nonfinite:
            return done("finding", f"{claim['key']} or the reported value is not a finite number (NaN or infinity); "
                        f"recomputed from the outputs it is {res['value']}", "find why the metric computation failed")
        if res["value"] is None or not math.isfinite(res["value"]):
            return done("inconclusive", f"recomputed {ro['metric']} is undefined for these outputs",
                        "check the population and the outputs", None)
        tol = recorded_tolerance(recorded, ro.get("recorded_decimals"))
        f["evidence"]["identity_tolerance"] = tol
        how = (f"threshold {ro['threshold']}, {ro['score_direction']}, threshold from {ro['threshold_source']}, "
               f"missing scores: {ro['missing_score_policy']}")
        if abs(res["value"] - float(recorded)) > tol:
            return done("finding", f"the run recorded {recorded}, but {ro['metric']} ({how}) recomputed from its "
                        f"pair scores and the ground truth is {res['value']}: the reported number is not the "
                        "declared metric", "fix the metric code or the declared definition")
        return done("pass", f"{claim['value']} is {ro['metric']} ({how}) of run {claim['run_id']}, recomputed "
                    "from its pair scores and the ground truth")
    if ro.get("metric") in O.CLASSIFICATION_METRICS | O.REGRESSION_METRICS:
        try:
            preds = O.read_predictions(output_path(root, run, ro["predictions_output"]))
            tg = ro["target"]
            tg_rec = next(i for i in run["inputs"] if i["id"] == tg["input"])
            targets = O.read_targets(root / tg_rec["path"], tg["id_col"], tg["target_col"])
            if ro["metric"] in O.REGRESSION_METRICS:
                res = O.regression_metric(preds, targets, metric=ro["metric"])
            else:
                res = O.classification_metric(
                    preds, targets, metric=ro["metric"], missing_prediction_policy=ro["missing_prediction_policy"],
                    average=ro.get("average"), positive_class=ro.get("positive_class"),
                    classes=ro.get("classes"), zero_division=ro.get("zero_division"))
        except (KeyError, StopIteration, O.OutputError, TypeError) as e:
            return done("inconclusive", f"could not recompute {ro['metric']}: {e}",
                        "complete the output definition in the contract, or fix the outputs", None)
        f["evidence"]["recomputed"] = res
        if nonfinite:
            return done("finding", f"{claim['key']} or the reported value is not a finite number (NaN or infinity); "
                        f"recomputed from the outputs it is {res['value']}", "find why the metric computation failed")
        if res["value"] is None or not math.isfinite(res["value"]):
            return done("inconclusive", f"recomputed {ro['metric']} is undefined for these outputs",
                        "check the population and the outputs", None)
        tol = recorded_tolerance(recorded, ro.get("recorded_decimals"))
        f["evidence"]["identity_tolerance"] = tol
        how = ", ".join(f"{k}={ro[k]}" for k in ("average", "positive_class", "missing_prediction_policy") if k in ro)
        if abs(res["value"] - float(recorded)) > tol:
            return done("finding",
                        f"the run recorded {recorded}, but {ro['metric']} ({how}) recomputed from its predictions "
                        f"and the target file is {res['value']}: the reported number is not the declared metric",
                        "fix the metric code or the declared definition")
        return done("pass", f"{claim['value']} is {ro['metric']} ({how}) of run {claim['run_id']}, "
                    "recomputed from its predictions and the target file")
    if nonfinite:
        return done("finding", f"{claim['key']} or the reported value is not a finite number (NaN or infinity)",
                    "find why the metric computation failed")
    return done("inconclusive", f"value is bound to run {claim['run_id']}, but metric {ro.get('metric')!r} "
                "has no built-in recomputation, so its definition is unchecked",
                "check the metric definition by hand on a small example", None)
