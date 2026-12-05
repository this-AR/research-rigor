"""Probe on a classification pipeline (predictions_csv), the tabular-leak case."""
import json
import textwrap

from research_rigor.contract import load, validate
from research_rigor.probe import run_probe

ROWS = [(f"r{i}", i % 7, (i * 3) % 5, int(i % 7 > 3), int(i % 7 > 3)) for i in range(40)]
# id, f1, f2, proxy (copy of the outcome, e.g. a post-outcome field), label

PIPE = '''
import argparse, csv, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--rows"); ap.add_argument("--out"); a = ap.parse_args()
rows = list(csv.DictReader(open(a.rows, encoding="utf-8")))
def predict(r):
    {body}
with open(Path(a.out) / "pred.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator=chr(10)); w.writerow(["id", "prediction"])
    for r in rows: w.writerow([r["id"], predict(r)])
acc = sum(predict(r) == int(r["label"]) for r in rows) / len(rows)
(Path(a.out) / "metrics.json").write_text(json.dumps({{"accuracy": acc}}))
'''
BODIES = {"leaky": 'return int(r["proxy"])', "clean": 'return int(int(r["f1"]) > 3)'}


def make(tmp_path, kind):
    root = tmp_path / kind
    (root / "rigor").mkdir(parents=True)
    with open(root / "rows.csv", "w", encoding="utf-8") as f:
        f.write("id,f1,f2,proxy,label\n" + "".join(",".join(map(str, r)) + "\n" for r in ROWS))
    (root / "pipe.py").write_text(textwrap.dedent(PIPE.format(body=BODIES[kind])), encoding="utf-8")
    contract = {
        "schema_version": "0.1", "experiment_id": kind, "question": "q", "task": "classification",
        "analysis_intent": "exploratory", "prior_exposure": {"final_outcomes_seen": "no"},
        "inputs": [{"id": "rows", "path": "rows.csv", "row_id": "id"}],
        "information_policy": {"model_inputs": ["rows.f1", "rows.f2"], "forbidden_model_inputs":
                               ["rows.proxy", "rows.label"]},
        "pipeline": {"workdir": "isolated", "argv": ["{python}", "pipe.py", "--rows", "{input:rows}", "--out", "{out}"],
                     "code": ["pipe.py"], "outputs": [{"id": "pred", "path": "pred.csv", "format": "predictions_csv"},
                                                       {"id": "metrics", "path": "metrics.json", "format": "json"}]},
        "required_outputs": [],
    }
    (root / "rigor/contract.json").write_text(json.dumps(contract), encoding="utf-8")
    c = load(root / "rigor/contract.json")
    assert [p for p in validate(c) if p.kind == "error"] == []
    return c


def test_proxy_feature_detected(tmp_path):
    assert run_probe(make(tmp_path, "leaky"), ["rows.proxy"], "pred")["result"] == "dependence_detected"


def test_clean_classifier_not_flagged_with_feature_control(tmp_path):
    rec = run_probe(make(tmp_path, "clean"), ["rows.proxy"], "pred")
    assert rec["result"] == "no_dependence_observed"
    assert rec["positive_control"]["column"] == "rows.f1"
