"""Classification/regression metric recomputation. Expected values are hand-derived."""
import json
import math
import textwrap

import pytest

from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.claims import add_claim, check_claim
from research_rigor.contract import load, validate
from research_rigor.probe import run_probe
from research_rigor.runs import execute

# labels [1,0,0,0], predictions [1,1,0,0] (the roadmap's oracle)
T = {"a": "1", "b": "0", "c": "0", "d": "0"}
P = {"a": "1", "b": "1", "c": "0", "d": "0"}


def cls(metric, preds=P, targets=T, **kw):
    kw.setdefault("missing_prediction_policy", "error")
    kw.setdefault("classes", ["0", "1"])
    kw.setdefault("zero_division", 0)
    return O.classification_metric(preds, targets, metric=metric, **kw)["value"]


def test_same_run_gives_distinct_metric_values():
    assert cls("accuracy") == pytest.approx(0.75)
    assert cls("f1", average="binary", positive_class="1") == pytest.approx(2 / 3)
    assert cls("f1", average="macro") == pytest.approx(11 / 15)  # (2/3 + 4/5) / 2
    assert cls("f1", average="micro") == pytest.approx(0.75)    # single-label micro = accuracy
    assert cls("precision", average="binary", positive_class="1") == pytest.approx(0.5)
    assert cls("recall", average="binary", positive_class="1") == pytest.approx(1.0)


def test_join_is_by_id_not_row_order():
    reordered = dict(reversed(list(P.items())))
    assert cls("accuracy", preds=reordered) == pytest.approx(0.75)


def test_missing_predictions_follow_the_declared_policy():
    partial = {"a": "1", "b": "1", "c": "0"}  # d missing
    with pytest.raises(O.OutputError, match="no prediction"):
        cls("accuracy", preds=partial)
    assert cls("accuracy", preds=partial, missing_prediction_policy="count_as_wrong") == pytest.approx(0.5)


def test_extra_prediction_ids_and_unknown_classes_fail():
    with pytest.raises(O.OutputError, match="not in the target file"):
        cls("accuracy", preds={**P, "z": "0"})
    with pytest.raises(O.OutputError, match="declared classes"):
        cls("f1", preds={**P, "a": "1.0"}, average="macro")  # "1.0" is not the class "1"


def test_zero_division_is_explicit():
    never_predicted = {"a": "0", "b": "0", "c": "0", "d": "0"}
    kw = dict(preds=never_predicted, average="binary", positive_class="1")
    assert cls("precision", zero_division=0, **kw) == 0
    assert cls("precision", zero_division=1, **kw) == 1


def test_regression_metrics():
    t, p = {"a": "1", "b": "2", "c": "3"}, {"a": "2", "b": "2", "c": "5"}  # errors 1, 0, 2
    assert O.regression_metric(p, t, metric="mae")["value"] == pytest.approx(1.0)
    assert O.regression_metric(p, t, metric="rmse")["value"] == pytest.approx(math.sqrt(5 / 3))
    with pytest.raises(O.OutputError, match="finite"):
        O.regression_metric({**p, "a": "nan"}, t, metric="mae")


# --- end to end: run, probe, claim, check -------------------------------------------------------

PIPE = '''
import argparse, csv, json
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--features", "--labels", "--out"): ap.add_argument(a)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.features, encoding="utf-8")))
labels = {{r["id"]: r["label"] for r in csv.DictReader(open(a.labels, encoding="utf-8"))}}
pred = {{r["id"]: {predict} for r in rows}}
with open(Path(a.out) / "pred.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator=chr(10)); w.writerow(["id", "prediction"])
    for k, v in pred.items(): w.writerow([k, v])
tp = sum(pred[k] == "1" and labels[k] == "1" for k in pred)
fp = sum(pred[k] == "1" and labels[k] != "1" for k in pred)
fn = sum(pred[k] != "1" and labels[k] == "1" for k in pred)
acc = sum(pred[k] == labels[k] for k in pred) / len(pred)
f1 = 2 * tp / (2 * tp + fp + fn)
(Path(a.out) / "metrics.json").write_text(json.dumps({{"accuracy": {reported}, "f1": f1}}))
'''
VARIANTS = {
    "honest": dict(predict='"1" if int(r["x"]) > 2 else "0"', reported="acc"),
    "mislabeled": dict(predict='"1" if int(r["x"]) > 2 else "0"', reported="f1"),  # F1 written as accuracy
    "peeking": dict(predict='labels[r["id"]]', reported="acc"),
}


def make(tmp_path, kind):
    root = tmp_path / kind
    (root / "rigor").mkdir(parents=True)
    (root / "features.csv").write_text("id,x\na,3\nb,3\nc,0\nd,0\n", encoding="utf-8")
    (root / "labels.csv").write_text("id,label\na,1\nb,0\nc,0\nd,0\n", encoding="utf-8")
    (root / "pipe.py").write_text(textwrap.dedent(PIPE.format(**VARIANTS[kind])), encoding="utf-8")
    contract = {
        "schema_version": "0.1", "experiment_id": kind, "question": "q", "task": "classification",
        "analysis_intent": "exploratory", "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [{"id": "features", "path": "features.csv", "row_id": "id"},
                   {"id": "labels", "path": "labels.csv"}],
        "information_policy": {"model_inputs": ["features.x"], "forbidden_model_inputs": [],
                               "join_keys": [], "evaluation_inputs": ["labels"]},
        "pipeline": {"workdir": "isolated", "code": ["pipe.py"],
                     "argv": ["{python}", "pipe.py", "--features", "{input:features}",
                              "--labels", "{input:labels}", "--out", "{out}"],
                     "outputs": [{"id": "pred", "path": "pred.csv", "format": "predictions_csv"},
                                 {"id": "metrics", "path": "metrics.json", "format": "json"}]},
        "required_outputs": [{"id": "acc", "metric": "accuracy", "split": "final",
                              "missing_prediction_policy": "error", "predictions_output": "pred",
                              "target": {"input": "labels", "id_col": "id", "target_col": "label"}}],
    }
    (root / "rigor/contract.json").write_text(json.dumps(contract), encoding="utf-8")
    c = load(root / "rigor/contract.json")
    assert validate(c) == []
    return c


def bind(c, run, value):
    obj = {"id": "c1", "output": "acc", "run_id": run["run_id"], "artifact": "metrics",
           "key": "/accuracy", "value": value, "decimals": 4}
    add_claim(c, obj)
    return check_claim(c, obj)


def test_honest_classifier_satisfies_check(tmp_path):
    c = make(tmp_path, "honest")
    assert bind(c, execute(c), 0.75)["status"] == "pass"
    assert run_check(c)["exit_code"] == 3  # the target column has not been probed yet
    probe = run_probe(c, ["labels.label"], "pred")
    assert probe["result"] == "no_dependence_observed"
    assert probe["positive_control"]["kind"] == "other_output_changed"
    assert run_check(c)["exit_code"] == 0


def test_f1_reported_as_accuracy_is_a_finding(tmp_path):
    c = make(tmp_path, "mislabeled")
    f = bind(c, execute(c), 0.6667)
    assert f["status"] == "finding"
    assert f["evidence"]["recomputed"]["value"] == pytest.approx(0.75)


def test_classifier_reading_the_target_is_detected(tmp_path):
    c = make(tmp_path, "peeking")
    assert bind(c, execute(c), 1.0)["status"] == "pass"  # the number is honest; the method is not
    assert run_probe(c, ["labels.label"], "pred")["result"] == "dependence_detected"
    assert run_check(c)["exit_code"] == 1


def test_contract_rejects_target_as_model_input(tmp_path):
    c = make(tmp_path, "honest")
    c.data["information_policy"]["model_inputs"].append("labels.label")
    c.data["information_policy"]["evaluation_inputs"] = []
    assert any(p.path.endswith(".target") for p in validate(c))
    c.data["required_outputs"][0].update(metric="f1", average="binary", classes=["0", "1"], zero_division=0)
    assert any(p.path.endswith(".positive_class") for p in validate(c))
