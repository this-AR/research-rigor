"""Regression tests from the independent final check of 0.6.0a1 (commit 90176a1).

Ported from the reviewer's file; the assertions specify the safe behaviour the check asked for.
"""
import json

import pytest

import test_tabular_metrics as T
import test_verification as V
from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.contract import load, validate
from research_rigor.probe import run_probe
from research_rigor.runs import execute, load_run


def record(name, value):  # the reviewer saved observations; the suite only asserts
    pass


def save(c):
    c.path.write_text(json.dumps(c.data, indent=2), encoding="utf-8")
    return load(c.path)


def test_explicit_label_column_is_checked_without_evaluation_input(tmp_path):
    c = T.make(tmp_path, "peeking")
    (c.root / "aux.csv").write_text((c.root / "labels.csv").read_text(encoding="utf-8"), encoding="utf-8")
    c.data["inputs"].append({"id": "aux", "path": "aux.csv"})
    c.data["information_policy"]["label_columns"] = ["aux.label"]
    c.data["pipeline"]["argv"] += ["--aux", "{input:aux}"]
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code = code.replace('("--features", "--labels", "--out")', '("--features", "--labels", "--out", "--aux")')
    code = code.replace('pred = {', 'aux = {r["id"]: r["label"] for r in csv.DictReader(open(a.aux, encoding="utf-8"))}\npred = {')
    code = code.replace('labels[r["id"]]', 'aux[r["id"]]')
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    c = save(c)
    assert validate(c) == []
    assert T.bind(c, execute(c), 1.0)["status"] == "pass"
    ordinary_probe = run_probe(c, ["labels.label"], "pred")
    before = run_check(c)
    extra_probe = run_probe(c, ["aux.label"], "pred")
    after = run_check(c)
    record("explicit_label_column", {"ordinary_target_probe": ordinary_probe["result"],
           "declared_aux_label_probe": extra_probe["result"], "before": before, "after": after})
    assert ordinary_probe["result"] == "no_dependence_observed"
    assert extra_probe["result"] == "dependence_detected"
    assert before["exit_code"] != 0 and after["exit_code"] == 1


def test_pair_probe_preserves_sample_identity(tmp_path):
    c = V.make(tmp_path, "honest")
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '''
expected = {"p1": "genuine", "p2": "genuine", "p3": "impostor", "p4": "impostor"}
with open(Path(a.out) / "scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["pair_id", "sample_a", "sample_b", "score"])
    for p in pairs:
        sample_b = p["b"] if p["relation"] == expected[p["pair_id"]] else "other_" + p["b"]
        w.writerow([p["pair_id"], p["a"], sample_b, s[p["pair_id"]]])
'''
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    assert V.bind(c, execute(c), 0.0)["status"] == "pass"
    probe = run_probe(c, ["pairs.relation"], "scores")
    check = run_check(c)
    sample_maps = []
    for run_id in [probe["baseline_runs"][0], probe["interventions"][0]["run_id"]]:
        run = load_run(c.root, run_id)
        path = c.root / next(o["path"] for o in run["outputs"] if o["id"] == "scores")
        sample_maps.append(O.read_pair_scores(path))
    record("pair_probe_identity", {"probe": probe, "check": check, "actual_pair_outputs": sample_maps})
    assert sample_maps[0] != sample_maps[1]
    assert probe["result"] != "no_dependence_observed" and check["exit_code"] != 0


@pytest.mark.parametrize("case", ["repeated", "self", "empty_sample"])
def test_ground_truth_pair_population_is_validated(tmp_path, case):
    pr = {"pair_col": "pair_id", "sample_a_col": "a", "sample_b_col": "b", "relation_col": "relation"}
    truth = dict(V.TRUTH)
    if case == "repeated":
        truth.update({f"p{i}": ("s3", "s1", "impostor") for i in range(5, 9)})
    elif case == "self":
        truth["p5"] = ("s6", "s6", "impostor")
    else:
        truth["p5"] = ("", "s6", "impostor")
    path = tmp_path / "truth.csv"
    path.write_text("pair_id,a,b,relation\n" + "".join(f"{p},{a},{b},{r}\n" for p, (a, b, r) in truth.items()), encoding="utf-8")
    try:
        read = O.read_pair_truth(path, pr)
        result = O.verification_rate(V.SCORES, read, metric="fmr_at_threshold", genuine="genuine", impostor="impostor",
                                     threshold=0.65, score_direction="higher_is_match", missing_score_policy="count_as_rejected")
    except O.OutputError:
        return
    record("pair_truth_" + case, {"truth": truth, "original_fmr": 0.5, "recomputed": result})
    pytest.fail("Invalid ground-truth pairs enter the denominator when the score is missing")


def test_nonfinite_reported_metric_is_not_verified(tmp_path):
    c = T.make(tmp_path, "honest")
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '\n(Path(a.out) / "metrics.json").write_text(json.dumps({"accuracy": float("inf"), "f1": f1}))\n'
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    claim = T.bind(c, execute(c), float("inf"))
    probe = run_probe(c, ["labels.label"], "pred")
    checked = run_check(c)
    record("nonfinite_claim", {"claim": claim, "probe": probe["result"], "check": checked})
    assert claim["evidence"]["recomputed"]["value"] == 0.75
    assert claim["status"] != "pass" and checked["exit_code"] != 0


def test_nonfinite_threshold_is_rejected(tmp_path):
    c = V.make(tmp_path, "honest")
    c.data["required_outputs"][0]["threshold"] = float("nan")
    c = save(c)
    problems = validate(c)
    claim = V.bind(c, execute(c), 0.0)
    probe = run_probe(c, ["pairs.relation"], "scores")
    checked = run_check(c)
    record("nonfinite_threshold", {"validation": [p.as_dict() for p in problems],
           "claim": claim, "probe": probe["result"], "check": checked})
    assert problems or claim["status"] != "pass" or checked["exit_code"] != 0


def test_duplicate_csv_headers_do_not_silently_select_a_prediction(tmp_path):
    c = T.make(tmp_path, "honest")
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '''
with open(Path(a.out) / "pred.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "prediction", "prediction"])
    for k in pred: w.writerow([k, pred[k], labels[k]])
(Path(a.out) / "metrics.json").write_text(json.dumps({"accuracy": 1.0}))
'''
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    claim = T.bind(c, execute(c), 1.0)
    record("duplicate_header", {"claim": claim})
    assert claim["status"] != "pass"
