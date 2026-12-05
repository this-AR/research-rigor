"""The experiment contract: what the experiment was allowed to do and must report.

The contract is the single machine-readable source of declared facts. Validation
never fills in convenient defaults: anything missing is reported so that
`check` can say "insufficient evidence" instead of passing.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .util import digest_obj, read_json

SCHEMA_VERSION = "0.1"
TASKS = {"ranking", "classification", "regression", "other"}
INTENTS = {"exploratory", "confirmatory", "descriptive"}
EXPOSURE = {"yes", "no", "unknown"}
SCOPES = {"full_procedure", "inference_only"}  # does argv re-fit the model, or only score?
SPLITS = {"development", "final", "single_labeled_set"}
CANDIDATE_POLICIES = {"full_declared_corpus", "sampled_candidates"}
OUTPUT_FORMATS = {"ranking_csv", "predictions_csv", "pair_scores_csv", "json"}

# Fields each supported metric needs before its value means anything.
METRIC_REQUIREMENTS = {
    "recall_at_k": ["split", "k", "aggregation", "empty_relevance_policy", "candidate_policy", "relevance", "ranking_output"],
    "ndcg_at_k": ["split", "k", "aggregation", "empty_relevance_policy", "candidate_policy", "gain", "relevance",
                  "ranking_output"],
    "accuracy": ["split", "predictions_output", "target", "missing_prediction_policy"],
    **{m: ["split", "predictions_output", "target", "missing_prediction_policy", "average", "classes",
           "zero_division"] for m in ("precision", "recall", "f1")},
    "mae": ["split", "predictions_output", "target", "missing_prediction_policy"],
    "rmse": ["split", "predictions_output", "target", "missing_prediction_policy"],
    **{m: ["split", "scores_output", "pairs", "score_direction", "threshold", "threshold_source",
           "missing_score_policy"] for m in ("fmr_at_threshold", "fnmr_at_threshold")},
}
SUPPORTED_AGGREGATIONS = {"recall_at_k": {"macro_by_query", "micro"}, "ndcg_at_k": {"macro_by_query"}}
GAINS = {"linear", "exponential"}
EMPTY_POLICIES = {"exclude_and_count", "count_as_zero"}
AVERAGES = {"binary", "macro", "micro"}
MISSING_PREDICTION_POLICIES = {"error", "count_as_wrong"}
SCORE_DIRECTIONS = {"higher_is_match", "lower_is_match"}
# Where the operating threshold came from. "evaluation_data" means it was tuned on the outcomes it is
# reported on: a valid description of those data, but not an independently calibrated operating point.
THRESHOLD_SOURCES = {"fixed_in_advance", "development_data", "evaluation_data"}
MISSING_SCORE_POLICIES = {"error", "count_as_rejected"}


@dataclass
class Problem:
    path: str          # where in the contract
    kind: str          # "error" (contradiction/invalid) or "missing" (needed, not declared)
    message: str

    def as_dict(self) -> dict:
        return {"path": self.path, "kind": self.kind, "message": self.message}


@dataclass
class Contract:
    data: dict
    path: Path

    @property
    def root(self) -> Path:
        """Project root: contract lives at <root>/rigor/contract.json."""
        return self.path.resolve().parent.parent

    @property
    def digest(self) -> str:
        return digest_obj(self.data)

    def input(self, input_id: str) -> dict | None:
        for item in self.data.get("inputs", []):
            if item.get("id") == input_id:
                return item
        return None

    def input_path(self, input_id: str) -> Path:
        item = self.input(input_id)
        if item is None:
            raise KeyError(f"unknown input {input_id!r}")
        return (self.root / item["path"]).resolve()

    def required_output(self, output_id: str) -> dict | None:
        for item in self.data.get("required_outputs", []):
            if item.get("id") == output_id:
                return item
        return None

    def pipeline_output(self, output_id: str) -> dict | None:
        for item in (self.data.get("pipeline") or {}).get("outputs", []):
            if item.get("id") == output_id:
                return item
        return None


def load(path: str | Path) -> Contract:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a contract must be a JSON object, got {type(data).__name__}")
    return Contract(data, Path(path))


def _columns(path: Path) -> list[str] | None:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return next(csv.reader(f), [])
    except (OSError, UnicodeDecodeError):
        return None


def _split_ref(ref: str) -> tuple[str, str] | None:
    if not isinstance(ref, str) or "." not in ref:
        return None
    input_id, column = ref.split(".", 1)
    return input_id, column


def validate(c: Contract) -> list[Problem]:
    d, out = c.data, []

    def need(cond: bool, path: str, msg: str, kind: str = "missing") -> None:
        if not cond:
            out.append(Problem(path, kind, msg))

    need(d.get("schema_version") == SCHEMA_VERSION, "schema_version",
         f"schema_version must be {SCHEMA_VERSION!r}", "error")
    for key in ("experiment_id", "question"):
        need(isinstance(d.get(key), str) and d[key].strip(), key, f"{key} is required")
    need(d.get("task") in TASKS, "task", f"task must be one of {sorted(TASKS)}")
    need(d.get("analysis_intent") in INTENTS, "analysis_intent",
         f"analysis_intent must be one of {sorted(INTENTS)}")
    exposure = (d.get("prior_exposure") or {}).get("final_outcomes_seen")
    need(exposure in EXPOSURE, "prior_exposure.final_outcomes_seen",
         f"say whether final outcomes were already seen: {sorted(EXPOSURE)}")
    if d.get("analysis_intent") == "confirmatory" and exposure in ("yes", "unknown"):
        out.append(Problem("analysis_intent", "error",
                           "a confirmatory claim needs final outcomes unseen before the plan; "
                           f"prior exposure is {exposure!r} (label the analysis exploratory or use new data)"))

    # Inputs and their columns.
    columns: dict[str, list[str] | None] = {}
    inputs = d.get("inputs") or []
    need(bool(inputs), "inputs", "declare at least one input")
    seen = set()
    for i, item in enumerate(inputs):
        p = f"inputs[{i}]"
        iid = item.get("id")
        need(isinstance(iid, str) and iid, f"{p}.id", "input id is required")
        if iid in seen:
            out.append(Problem(f"{p}.id", "error", f"duplicate input id {iid!r}"))
        seen.add(iid)
        need(isinstance(item.get("path"), str), f"{p}.path", "input path is required")
        if isinstance(item.get("path"), str):
            path = (c.root / item["path"])
            if not path.exists():
                out.append(Problem(f"{p}.path", "error", f"input file not found: {item['path']}"))
            elif item.get("format", "csv") == "csv":
                columns[iid] = _columns(path)
                rid = item.get("row_id")
                if rid and columns[iid] is not None and rid not in columns[iid]:
                    out.append(Problem(f"{p}.row_id", "error", f"row_id {rid!r} is not a column"))

    # Information policy: allowed vs forbidden model inputs.
    pol = d.get("information_policy") or {}
    need(bool(pol.get("model_inputs")), "information_policy.model_inputs",
         "declare exactly which input columns the model may use")
    for key in ("model_inputs", "forbidden_model_inputs", "join_keys", "label_columns"):
        for j, ref in enumerate(pol.get(key) or []):
            parts = _split_ref(ref)
            path = f"information_policy.{key}[{j}]"
            if parts is None:
                out.append(Problem(path, "error", f"use 'input_id.column', got {ref!r}"))
                continue
            iid, col = parts
            if iid not in columns and c.input(iid) is None:
                out.append(Problem(path, "error", f"unknown input {iid!r}"))
            elif columns.get(iid) is not None and col not in columns[iid]:
                out.append(Problem(path, "error", f"column {col!r} not in input {iid!r}"))
    # Every column of a model-facing input must be classified: allowed, forbidden, or a key.
    # An unclassified column (e.g. a full_text copy of the abstract) would escape every probe.
    classified = set(pol.get("model_inputs") or []) | set(pol.get("forbidden_model_inputs") or []) \
        | set(pol.get("join_keys") or [])
    model_facing = {r.split(".", 1)[0] for r in pol.get("model_inputs") or [] if "." in r}
    for iid in sorted(model_facing):
        item = c.input(iid) or {}
        for col in columns.get(iid) or []:
            ref = f"{iid}.{col}"
            if ref not in classified and col != item.get("row_id"):
                out.append(Problem("information_policy", "missing",
                                   f"column {ref} is unclassified: list it as a model input, a forbidden "
                                   "input, or a join key"))
    for j, iid in enumerate(pol.get("evaluation_inputs") or []):
        if c.input(iid) is None:
            out.append(Problem(f"information_policy.evaluation_inputs[{j}]", "error",
                               f"evaluation_inputs lists input ids; {iid!r} is not a declared input"))
        elif any(r.split(".", 1)[0] == iid for r in pol.get("model_inputs") or []):
            out.append(Problem(f"information_policy.evaluation_inputs[{j}]", "error",
                               f"{iid!r} holds evaluation labels but is also listed as a model input"))
    both = set(pol.get("model_inputs") or []) & set(pol.get("forbidden_model_inputs") or [])
    for ref in sorted(both):
        out.append(Problem("information_policy", "error", f"{ref} is both allowed and forbidden"))

    # Pipeline declaration (needed only for run/probe; check never executes it).
    pipe = d.get("pipeline")
    if pipe is None:
        out.append(Problem("pipeline", "missing", "no pipeline declared: `rigor run` and `rigor probe` "
                                                  "need pipeline.argv and pipeline.outputs"))
    else:
        if pipe.get("workdir", "project") not in ("project", "isolated"):
            out.append(Problem("pipeline.workdir", "error", "workdir must be 'project' or 'isolated'"))
        if pipe.get("scope", "full_procedure") not in SCOPES:
            out.append(Problem("pipeline.scope", "error", f"scope must be one of {sorted(SCOPES)}"))
        need(isinstance(pipe.get("argv"), list) and all(isinstance(a, str) for a in pipe["argv"]),
             "pipeline.argv", "argv must be a list of strings (no shell command line)", "error")
        if pipe.get("argv") == [] or not pipe.get("outputs"):
            out.append(Problem("pipeline", "missing", "pipeline.argv and pipeline.outputs are empty"))
        for k, rel in enumerate(pipe.get("code") or []):
            if not (c.root / rel).exists():
                out.append(Problem(f"pipeline.code[{k}]", "error", f"code file or folder not found: {rel}"))
        for k, o in enumerate(pipe.get("outputs") or []):
            op = str(o.get("path", ""))
            if not op or Path(op).is_absolute() or PurePosixPath(op.replace("\\", "/")).is_absolute()                     or ".." in PurePosixPath(op.replace("\\", "/")).parts or ":" in op:
                out.append(Problem(f"pipeline.outputs[{k}].path", "error",
                                   "output paths must be relative and stay inside the run's {out} folder"))
            if o.get("format") not in OUTPUT_FORMATS:
                out.append(Problem(f"pipeline.outputs[{k}].format", "error",
                                   f"format must be one of {sorted(OUTPUT_FORMATS)}"))

    # Required outputs: a metric name alone is not a definition.
    for i, ro in enumerate(d.get("required_outputs") or []):
        p = f"required_outputs[{i}]"
        need(isinstance(ro.get("id"), str), f"{p}.id", "output id is required")
        metric = ro.get("metric")
        for field, allowed in (("split", SPLITS), ("candidate_policy", CANDIDATE_POLICIES), ("gain", GAINS)):
            if field in ro and ro[field] not in allowed:
                out.append(Problem(f"{p}.{field}", "error", f"must be one of {sorted(allowed)}"))
        if metric not in METRIC_REQUIREMENTS:
            out.append(Problem(f"{p}.metric", "missing",
                               f"metric {metric!r} has no built-in definition; it can be reported "
                               "but its identity cannot be checked (supported: "
                               f"{sorted(METRIC_REQUIREMENTS)})"))
            continue
        for field in METRIC_REQUIREMENTS[metric]:
            need(field in ro, f"{p}.{field}", f"{metric} needs {field!r} to be defined")
        if "aggregation" in ro and ro["aggregation"] not in SUPPORTED_AGGREGATIONS[metric]:
            out.append(Problem(f"{p}.aggregation", "error",
                               f"aggregation must be one of {sorted(SUPPORTED_AGGREGATIONS[metric])}"))
        if "empty_relevance_policy" in ro and ro["empty_relevance_policy"] not in EMPTY_POLICIES:
            out.append(Problem(f"{p}.empty_relevance_policy", "error",
                               f"must be one of {sorted(EMPTY_POLICIES)}"))
        if "k" in ro and not (isinstance(ro["k"], int) and ro["k"] > 0):
            out.append(Problem(f"{p}.k", "error", "k must be a positive integer"))
        rel = ro.get("relevance") or {}
        if "relevance" in ro and c.input(rel.get("input", "")) is None:
            out.append(Problem(f"{p}.relevance.input", "error", "relevance must name a declared input"))
        if "ranking_output" in ro and c.pipeline_output(ro["ranking_output"]) is None:
            out.append(Problem(f"{p}.ranking_output", "error", "must name a declared pipeline output"))
        if "predictions_output" in ro and (c.pipeline_output(ro["predictions_output"]) or {}).get(
                "format") != "predictions_csv":
            out.append(Problem(f"{p}.predictions_output", "error", "must name a declared predictions_csv output"))
        if "target" in ro:
            tg = ro["target"] if isinstance(ro["target"], dict) else {}
            if c.input(tg.get("input", "")) is None or not tg.get("id_col") or not tg.get("target_col"):
                out.append(Problem(f"{p}.target", "error", "target needs a declared input, id_col and target_col"))
            elif f"{tg['input']}.{tg['target_col']}" in (pol.get("model_inputs") or []):
                out.append(Problem(f"{p}.target", "error",
                                   f"{tg['input']}.{tg['target_col']} is the target but is listed as a model input"))
        mpp = ro.get("missing_prediction_policy")
        if mpp is not None and (mpp not in MISSING_PREDICTION_POLICIES
                                or (metric in ("mae", "rmse") and mpp != "error")):
            out.append(Problem(f"{p}.missing_prediction_policy", "error",
                               "must be 'error' for mae/rmse, else one of "
                               f"{sorted(MISSING_PREDICTION_POLICIES)}"))
        if "average" in ro and ro["average"] not in AVERAGES:
            out.append(Problem(f"{p}.average", "error", f"must be one of {sorted(AVERAGES)}"))
        if ro.get("average") == "binary" and "positive_class" not in ro:
            out.append(Problem(f"{p}.positive_class", "missing", "binary averaging needs positive_class"))
        if "classes" in ro and not (isinstance(ro["classes"], list) and len(ro["classes"]) >= 2
                                    and len(set(map(str, ro["classes"]))) == len(ro["classes"])):
            out.append(Problem(f"{p}.classes", "error", "classes must list at least two distinct labels"))
        elif "positive_class" in ro and "classes" in ro and str(ro["positive_class"]) not in map(str, ro["classes"]):
            out.append(Problem(f"{p}.positive_class", "error", "positive_class must be one of classes"))
        if "recorded_decimals" in ro and not (isinstance(ro["recorded_decimals"], int)
                                              and 0 <= ro["recorded_decimals"] <= 12):
            out.append(Problem(f"{p}.recorded_decimals", "error", "recorded_decimals must be an integer 0-12"))
        if "scores_output" in ro and (c.pipeline_output(ro["scores_output"]) or {}).get(
                "format") != "pair_scores_csv":
            out.append(Problem(f"{p}.scores_output", "error", "must name a declared pair_scores_csv output"))
        if "pairs" in ro:
            pr = ro["pairs"] if isinstance(ro["pairs"], dict) else {}
            keys = ("pair_col", "sample_a_col", "sample_b_col", "relation_col")
            if c.input(pr.get("input", "")) is None or not all(pr.get(k) for k in keys) \
                    or "genuine" not in pr or "impostor" not in pr or str(pr["genuine"]) == str(pr["impostor"]):
                out.append(Problem(f"{p}.pairs", "error", "pairs needs a declared input, pair_col, sample_a_col, "
                                   "sample_b_col, relation_col, and distinct genuine and impostor values"))
            elif any(f"{pr['input']}.{pr['relation_col']}" == r for r in pol.get("model_inputs") or []):
                out.append(Problem(f"{p}.pairs", "error", "the genuine/impostor relation is listed as a model input"))
        for field, allowed in (("score_direction", SCORE_DIRECTIONS), ("threshold_source", THRESHOLD_SOURCES),
                               ("missing_score_policy", MISSING_SCORE_POLICIES)):
            if field in ro and ro[field] not in allowed:
                out.append(Problem(f"{p}.{field}", "error", f"must be one of {sorted(allowed)}"))
        if "threshold" in ro and (isinstance(ro["threshold"], bool) or not isinstance(ro["threshold"], (int, float))
                                  or not math.isfinite(ro["threshold"])):
            out.append(Problem(f"{p}.threshold", "error", "threshold must be a finite number"))
        if ro.get("threshold_source") == "evaluation_data" and d.get("analysis_intent") == "confirmatory":
            out.append(Problem(f"{p}.threshold_source", "error", "a threshold chosen on the evaluation outcomes "
                               "can't support a confirmatory claim about an operating point; tune it on development "
                               "data, or label the analysis exploratory or descriptive"))
        if "zero_division" in ro and ro["zero_division"] not in (0, 1):
            out.append(Problem(f"{p}.zero_division", "error", "zero_division must be 0 or 1"))

    # Sample manifests: which samples play which role, and which roles must not share a unit.
    for i, m in enumerate(d.get("manifests") or []):
        p = f"manifests[{i}]"
        if not isinstance(m, dict) or c.input(m.get("input", "")) is None:
            out.append(Problem(f"{p}.input", "error", "a manifest must name a declared input"))
            continue
        cols = columns.get(m["input"]) or []
        for field in ("sample_id", "role"):
            need(bool(m.get(field)), f"{p}.{field}", f"declare the {field} column")
        for field in ("sample_id", "role", "parent_col", "asset_col", "asset_sha256_col"):
            if m.get(field) and cols and m[field] not in cols:
                out.append(Problem(f"{p}.{field}", "error", f"column {m[field]!r} not in input {m['input']!r}"))
        roles = m.get("roles")
        if not (isinstance(roles, list) and roles and all(isinstance(r, str) and r for r in roles)):
            out.append(Problem(f"{p}.roles", "missing", "list the role values this manifest may contain"))
            roles = []
        for k, rule in enumerate(m.get("disjoint") or []):
            rp = f"{p}.disjoint[{k}]"
            if isinstance(rule, dict) and rule.get("lineage") and not m.get("parent_col"):
                out.append(Problem(f"{p}.parent_col", "error", "a lineage rule needs parent_col: without it every "
                                   "sample would count as its own original and the rule could not fail"))
            rs = rule.get("roles") if isinstance(rule, dict) else None
            if not (isinstance(rs, list) and len(set(rs)) >= 2 and set(rs) <= set(roles)):
                out.append(Problem(f"{rp}.roles", "error", "name at least two distinct declared roles"))
            if isinstance(rule, dict) and bool(rule.get("lineage")) == bool(rule.get("column")):
                out.append(Problem(rp, "error", "give exactly one of 'column' or 'lineage': true"))
            elif isinstance(rule, dict) and rule.get("column") and cols and rule["column"] not in cols:
                out.append(Problem(f"{rp}.column", "error", f"column {rule['column']!r} not in input {m['input']!r}"))
    for k, rel in enumerate((d.get("pipeline") or {}).get("dependencies") or []):
        if not (c.root / rel).exists():
            out.append(Problem(f"pipeline.dependencies[{k}]", "error", f"dependency not found: {rel}"))

    for j, item in enumerate(d.get("unresolved") or []):
        out.append(Problem(f"unresolved[{j}]", "missing", f"unresolved: {item}"))
    return out


def template(experiment_id: str, question: str) -> dict[str, Any]:
    """A draft for `rigor init`. Unknowns are listed, never guessed."""
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "question": question,
        "task": "other",
        "analysis_intent": "exploratory",
        "prior_exposure": {"final_outcomes_seen": "unknown"},
        "inputs": [],
        "information_policy": {"model_inputs": [], "forbidden_model_inputs": [], "join_keys": [],
                               "evaluation_inputs": []},
        "pipeline": {"scope": "full_procedure", "workdir": "isolated", "argv": [], "code": [], "env": {}, "timeout_s": 3600,
                     "outputs": []},
        "required_outputs": [],
        "unresolved": [
            "declare inputs (id, path, row_id)",
            "declare which columns the model may and may not use",
            "define each required output (metric, aggregation, split, ...)",
            "confirm whether final outcomes were seen before this plan",
            "declare pipeline.argv and pipeline.outputs (see references/contract.md)",
        ],
    }
