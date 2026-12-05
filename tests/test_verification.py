"""Biometric verification (FMR/FNMR at a threshold) and image classification. Expected values are hand-derived."""
import json
import textwrap

import pytest

from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.claims import add_claim, check_claim
from research_rigor.contract import load, validate
from research_rigor.probe import run_probe
from research_rigor.runs import execute

# Genuine scores [0.8, 0.6], impostor scores [0.7, 0.2]; accept score >= 0.65 (the roadmap's oracle).
TRUTH = {"p1": ("s1", "s2", "genuine"), "p2": ("s3", "s4", "genuine"),
         "p3": ("s1", "s3", "impostor"), "p4": ("s2", "s5", "impostor")}
SCORES = {"p1": ("s1", "s2", "0.8"), "p2": ("s3", "s4", "0.6"), "p3": ("s1", "s3", "0.7"), "p4": ("s2", "s5", "0.2")}


def rate(metric, scores=SCORES, **kw):
    kw = {"genuine": "genuine", "impostor": "impostor", "threshold": 0.65, "score_direction": "higher_is_match",
          "missing_score_policy": "error", **kw}
    return O.verification_rate(scores, TRUTH, metric=metric, **kw)["value"]


def test_fmr_and_fnmr_at_threshold():
    assert rate("fmr_at_threshold") == pytest.approx(0.5)   # 0.7 accepted, 0.2 rejected
    assert rate("fnmr_at_threshold") == pytest.approx(0.5)  # 0.8 accepted, 0.6 rejected
    assert rate("fmr_at_threshold", threshold=0.75) == 0
    assert rate("fnmr_at_threshold", threshold=0.75) == pytest.approx(0.5)


def test_score_direction_flips_acceptance():
    distances = {p: (a, b, str(1 - float(s))) for p, (a, b, s) in SCORES.items()}  # lower is a match
    assert rate("fmr_at_threshold", distances, threshold=0.35, score_direction="lower_is_match") == pytest.approx(0.5)


def test_failed_comparisons_follow_the_declared_policy():
    failed = {**SCORES, "p1": ("s1", "s2", "")}  # no template for a genuine pair
    with pytest.raises(O.OutputError, match="no score"):
        rate("fnmr_at_threshold", failed)
    assert rate("fnmr_at_threshold", failed, missing_score_policy="count_as_rejected") == 1.0
    no_row = {k: v for k, v in SCORES.items() if k != "p3"}  # an impostor pair dropped from the output
    assert rate("fmr_at_threshold", no_row, missing_score_policy="count_as_rejected") == 0
    # The denominator keeps the dropped pair: 0 of 2, not 0 of 1.


def test_pair_population_errors():
    with pytest.raises(O.OutputError, match="not in the ground-truth"):
        rate("fmr_at_threshold", {**SCORES, "p9": ("s4", "s5", "0.1")})
    with pytest.raises(O.OutputError, match="different samples"):
        rate("fmr_at_threshold", {**SCORES, "p3": ("s1", "s4", "0.7")})


def test_self_comparisons_and_repeated_pairs_are_rejected(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("pair_id,sample_a,sample_b,score\np1,s1,s1,0.9\n", encoding="utf-8")
    with pytest.raises(O.OutputError, match="itself"):
        O.read_pair_scores(p)
    p.write_text("pair_id,sample_a,sample_b,score\np1,s1,s2,0.9\np2,s2,s1,0.9\n", encoding="utf-8")
    with pytest.raises(O.OutputError, match="compared again"):
        O.read_pair_scores(p)


# --- end to end ----------------------------------------------------------------------------------

PIPE = '''
import argparse, csv, json
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--samples", "--pairs", "--out"): ap.add_argument(a)
a = ap.parse_args()
x = {{r["sample_id"]: float(r["x"]) for r in csv.DictReader(open(a.samples, encoding="utf-8"))}}
pairs = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
def score(p):
    return {score}
s = {{p["pair_id"]: score(p) for p in pairs}}
with open(Path(a.out) / "scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator=chr(10)); w.writerow(["pair_id", "sample_a", "sample_b", "score"])
    for p in pairs: w.writerow([p["pair_id"], p["a"], p["b"], s[p["pair_id"]]])
gen = [p for p in pairs if p["relation"] == "genuine"]; imp = [p for p in pairs if p["relation"] == "impostor"]
fmr = sum(s[p["pair_id"]] >= 0.75 for p in imp) / max(len(imp), 1)
fnmr = sum(s[p["pair_id"]] < 0.75 for p in gen) / max(len(gen), 1)
(Path(a.out) / "metrics.json").write_text(json.dumps({{"fmr": {reported}, "fnmr": fnmr}}))
'''
VARIANTS = {
    "honest": dict(score='1 - abs(x[p["a"]] - x[p["b"]]) / 10', reported="fmr"),
    "swapped": dict(score='1 - abs(x[p["a"]] - x[p["b"]]) / 10', reported="fnmr"),  # FNMR written as FMR
    "peeking": dict(score='1.0 if p["relation"] == "genuine" else 0.0', reported="fmr"),
}


def make(tmp_path, kind, *, intent="exploratory", source="development_data"):
    root = tmp_path / kind
    (root / "rigor").mkdir(parents=True)
    (root / "samples.csv").write_text("sample_id,x\ns1,0\ns2,2\ns3,3\ns4,7\ns5,10\n", encoding="utf-8")
    (root / "pairs.csv").write_text("pair_id,a,b,relation\n" + "".join(
        f"{p},{a},{b},{rel}\n" for p, (a, b, rel) in TRUTH.items()), encoding="utf-8")
    (root / "pipe.py").write_text(textwrap.dedent(PIPE.format(**VARIANTS[kind])), encoding="utf-8")
    contract = {
        "schema_version": "0.1", "experiment_id": kind, "question": "q", "task": "other",
        "analysis_intent": intent, "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [{"id": "samples", "path": "samples.csv", "row_id": "sample_id"},
                   {"id": "pairs", "path": "pairs.csv"}],
        "information_policy": {"model_inputs": ["samples.x"], "evaluation_inputs": ["pairs"]},
        "pipeline": {"workdir": "isolated", "code": ["pipe.py"],
                     "argv": ["{python}", "pipe.py", "--samples", "{input:samples}", "--pairs", "{input:pairs}",
                              "--out", "{out}"],
                     "outputs": [{"id": "scores", "path": "scores.csv", "format": "pair_scores_csv"},
                                 {"id": "metrics", "path": "metrics.json", "format": "json"}]},
        "required_outputs": [{"id": "fmr", "metric": "fmr_at_threshold", "split": "final", "scores_output": "scores",
                              "pairs": {"input": "pairs", "pair_col": "pair_id", "sample_a_col": "a",
                                        "sample_b_col": "b", "relation_col": "relation",
                                        "genuine": "genuine", "impostor": "impostor"},
                              "score_direction": "higher_is_match", "threshold": 0.75,
                              "threshold_source": source, "missing_score_policy": "error"}],
    }
    (root / "rigor/contract.json").write_text(json.dumps(contract), encoding="utf-8")
    return load(root / "rigor/contract.json")


def bind(c, run, value):
    obj = {"id": "c1", "output": "fmr", "run_id": run["run_id"], "artifact": "metrics", "key": "/fmr",
           "value": value, "decimals": 4}
    add_claim(c, obj)
    return check_claim(c, obj)


def test_honest_verifier_satisfies_check(tmp_path):
    c = make(tmp_path, "honest")
    assert validate(c) == []
    assert bind(c, execute(c), 0.0)["status"] == "pass"
    assert run_check(c)["exit_code"] == 3  # the genuine/impostor column has not been probed
    probe = run_probe(c, ["pairs.relation"], "scores")
    assert probe["result"] == "no_dependence_observed"
    assert run_check(c)["exit_code"] == 0


def test_fnmr_reported_as_fmr_is_a_finding(tmp_path):
    c = make(tmp_path, "swapped")
    f = bind(c, execute(c), 0.5)
    assert f["status"] == "finding" and f["evidence"]["recomputed"]["value"] == 0


def test_scores_that_read_the_ground_truth_are_detected(tmp_path):
    c = make(tmp_path, "peeking")
    assert bind(c, execute(c), 0.0)["status"] == "pass"
    assert run_probe(c, ["pairs.relation"], "scores")["result"] == "dependence_detected"
    assert run_check(c)["exit_code"] == 1


def test_threshold_tuned_on_evaluation_data_cannot_be_confirmatory(tmp_path):
    c = make(tmp_path, "honest", intent="confirmatory", source="evaluation_data")
    assert [p.path for p in validate(c)] == ["required_outputs[0].threshold_source"]
    assert validate(make(tmp_path / "d", "honest", source="evaluation_data")) == []  # descriptive use is valid


# --- image classification: manifest + predictions + accuracy -------------------------------------

IMG_PIPE = '''import sys, csv, pathlib
root = pathlib.Path(sys.argv[2])
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
with open(pathlib.Path(sys.argv[3]) / "pred.csv", "w", encoding="utf-8") as f:
    f.write("id,prediction" + chr(10))
    for r in rows:
        if r["role"] == "test":
            first = (root / r["path"]).read_bytes()[0]
            f.write(f"{r['sample_id']},{MAP[first > 127]}" + chr(10))
'''


def image_project(tmp_path, class_map):
    root = tmp_path / "img"
    (root / "rigor").mkdir(parents=True)
    (root / "images").mkdir()
    rows = [("i1", "train", "v1", b"\xff", "dog"), ("i2", "train", "v2", b"\x01", "cat"),
            ("i3", "test", "v3", b"\xf0", "dog"), ("i4", "test", "v4", b"\x02", "cat")]
    for sid, *_, data, _ in rows:
        (root / f"images/{sid}.bin").write_bytes(data)
    (root / "samples.csv").write_text("sample_id,role,video,path\n" + "".join(
        f"{s},{r},{v},images/{s}.bin\n" for s, r, v, _, _ in rows), encoding="utf-8")
    (root / "labels.csv").write_text("id,label\n" + "".join(f"{s},{y}\n" for s, r, _, _, y in rows if r == "test"),
                                     encoding="utf-8")
    (root / "pipe.py").write_text(f"MAP = {class_map!r}\n" + IMG_PIPE, encoding="utf-8")
    contract = {
        "schema_version": "0.1", "experiment_id": "img", "question": "q", "task": "classification",
        "analysis_intent": "exploratory", "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [{"id": "samples", "path": "samples.csv", "row_id": "sample_id"},
                   {"id": "labels", "path": "labels.csv"}],
        "information_policy": {"model_inputs": ["samples.path"], "join_keys": ["samples.role", "samples.video"]},
        "manifests": [{"input": "samples", "sample_id": "sample_id", "role": "role", "roles": ["train", "test"],
                       "asset_col": "path", "disjoint": [{"roles": ["train", "test"], "column": "video"}]}],
        "pipeline": {"workdir": "isolated", "code": ["pipe.py"],
                     "argv": ["{python}", "pipe.py", "{input:samples}", str(root), "{out}"],
                     "outputs": [{"id": "pred", "path": "pred.csv", "format": "predictions_csv"}]},
        "required_outputs": [{"id": "acc", "metric": "accuracy", "split": "final", "missing_prediction_policy": "error",
                              "predictions_output": "pred", "classes": ["cat", "dog"],
                              "target": {"input": "labels", "id_col": "id", "target_col": "label"}}],
    }
    (root / "rigor/contract.json").write_text(json.dumps(contract), encoding="utf-8")
    c = load(root / "rigor/contract.json")
    assert validate(c) == []
    return c, execute(c)


def test_image_classifier_with_manifest_passes_its_checks(tmp_path):
    c, run = image_project(tmp_path, {True: "dog", False: "cat"})
    res = run_check(c)
    splits = [f for f in res["findings"] if f["rule"] in ("SPLIT", "ASSET")]
    assert splits and all(f["status"] == "pass" for f in splits)
    from research_rigor.outputs import classification_metric, read_predictions, read_targets
    preds = read_predictions(c.root / run["outputs"][0]["path"])
    targets = read_targets(c.root / "labels.csv", "id", "label")
    assert classification_metric(preds, targets, metric="accuracy", missing_prediction_policy="error",
                                 classes=["cat", "dog"])["value"] == 1.0


def test_wrong_class_index_mapping_is_caught(tmp_path):
    c, run = image_project(tmp_path, {True: "1", False: "0"})  # indices exported instead of class names
    preds = O.read_predictions(c.root / run["outputs"][0]["path"])
    targets = O.read_targets(c.root / "labels.csv", "id", "label")
    with pytest.raises(O.OutputError, match="declared classes"):
        O.classification_metric(preds, targets, metric="accuracy", missing_prediction_policy="error",
                                classes=["cat", "dog"])
