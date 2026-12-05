"""Regression tests from the independent review of 0.5.0a1 (commit 34cb6d1).

Ported from the reviewer's file. The assertions specify the safe behaviour the review asked for.
"""
import os

import pytest

import test_manifest as M
import test_tabular_metrics as T
from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.contract import load, validate
from research_rigor.manifest import check_manifests
from research_rigor.probe import run_probe
from research_rigor.runs import execute, staleness
from research_rigor.util import sha256_file
import json


def record(name, value):  # the review saved observations; the suite only asserts
    pass


def save(c):
    c.path.write_text(json.dumps(c.data, indent=2), encoding="utf-8")
    return load(c.path)


ASSET_SCORE = '''import sys, csv, pathlib
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
weights = pathlib.Path(sys.argv[2]).read_bytes()
root = pathlib.Path(sys.argv[4])
with open(pathlib.Path(sys.argv[3]) / "scores.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "prediction"])
    for row in rows:
        writer.writerow([row["sample_id"], sum((root / row["path"]).read_bytes()) + sum(weights)])
'''


def asset_project(tmp_path, rows=M.ROWS):
    c = M.make(tmp_path, rows, pipeline=M.PIPE)
    (c.root / "model").mkdir()
    (c.root / "model/weights.bin").write_bytes(b"v1")
    (c.root / "score.py").write_text(ASSET_SCORE, encoding="utf-8")
    c.data["pipeline"]["argv"].append(str(c.root))
    c = save(c)
    assert validate(c) == []
    return c


def test_declared_targets_cannot_escape_label_checks(tmp_path):
    c = T.make(tmp_path, "peeking")
    c.data["information_policy"]["evaluation_inputs"] = []
    c = save(c)
    validation = validate(c)
    claim = T.bind(c, execute(c), 1.0)
    before = run_check(c)
    probe = run_probe(c, ["labels.label"], "pred")
    after = run_check(c)
    record("target_probe_bypass", {"validation": [str(x) for x in validation],
           "claim": claim, "check_without_probe": before, "actual_probe_result": probe["result"],
           "check_after_detecting_leak": after})
    assert validation == []
    assert claim["status"] == "pass"
    assert probe["result"] == "dependence_detected"
    assert before["exit_code"] != 0, "A declared evaluation target must require a label-use check"


def test_lineage_rule_requires_parent_mapping(tmp_path):
    c = asset_project(tmp_path, M.ROWS + [("s7", "probe", "E", "s1", "img/s7.png")])
    with_mapping = check_manifests(c)
    assert any(x["status"] == "finding" and "lineage" in x["subject"] for x in with_mapping)
    del c.data["manifests"][0]["parent_col"]
    c = save(c)
    validation = validate(c)
    without_mapping = run_check(c)
    record("lineage_without_mapping", {"with_mapping": with_mapping,
           "validation_without_mapping": [str(x) for x in validation], "check": without_mapping})
    assert validation or without_mapping["exit_code"] != 0, "Missing ancestry mapping must not yield a lineage pass"


def test_normalized_duplicate_prediction_ids_are_rejected(tmp_path):
    c = T.make(tmp_path, "honest")
    # b is wrong in the real predictions. A second spelling of b silently overwrites it.
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '\nwith open(Path(a.out) / "pred.csv", "a", encoding="utf-8") as f: f.write(" b,0\\n")\n'
    code += '(Path(a.out) / "metrics.json").write_text(\'{"accuracy":1.0}\')\n'
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    run = execute(c)
    claim = T.bind(c, run, 1.0)
    with pytest.raises(O.OutputError, match="appears twice"):  # rejected when read, before any join
        O.read_predictions(c.root / next(o["path"] for o in run["outputs"] if o["id"] == "pred"))
    assert claim["status"] != "pass", "Two prediction rows map to the same target ID and must not be collapsed"


def test_artifact_precision_is_not_lost_before_metric_comparison(tmp_path):
    c = T.make(tmp_path, "honest")
    # 24/25 correct, while the artifact explicitly reports four decimal places.
    (c.root / "features.csv").write_text("id,x\n" + "".join(f"x{i},3\n" for i in range(25)), encoding="utf-8")
    (c.root / "labels.csv").write_text("id,label\n" + "".join(f"x{i},{int(i != 24)}\n" for i in range(25)), encoding="utf-8")
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '\n(Path(a.out) / "metrics.json").write_text(\'{"accuracy":1.0000}\')\n'
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    run = execute(c)
    claim = T.bind(c, run, 1.0)
    record("metric_precision", {"artifact_literal": '{"accuracy":1.0000}', "claim": claim})
    assert claim["evidence"]["recomputed"]["value"] == pytest.approx(0.96)
    assert claim["status"] == "finding", "0.9600 does not match a recorded value of 1.0000"


def test_asset_content_change_is_not_hidden_by_preserved_metadata(tmp_path):
    c = asset_project(tmp_path)
    run = execute(c)
    p = c.root / "img/s4.png"
    old_stat, old_hash = p.stat(), sha256_file(p)
    p.write_bytes(b"pixels of z4")  # Same byte count, changed content.
    os.utime(p, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    cached = staleness(c, run)
    fresh = staleness(c, run)
    record("asset_hash_cache", {"old_hash": old_hash, "new_hash": sha256_file(p),
           "cached_staleness": cached, "fresh_staleness": fresh})
    assert old_hash != sha256_file(p)
    assert fresh
    assert cached, "Run freshness must depend on asset bytes, not a long-lived size/mtime cache"


def test_probe_asset_evidence_follows_overridden_manifest(tmp_path):
    c = asset_project(tmp_path)
    override_asset = c.root / "img/alternate.png"
    override_asset.write_bytes(b"actual asset used by intervention")
    override = c.root / "probe_samples.csv"
    override.write_text("sample_id,role,subject,parent,path\ns4,probe,C,,img/alternate.png\n", encoding="utf-8")
    run = execute(c, overrides={"samples": override}, parent="review-probe")
    assert run["status"] == "complete", run
    assert staleness(c, run) == []
    before = O.read_predictions(c.root / run["outputs"][0]["path"])
    override_asset.write_bytes(b"changed intervention asset")
    stale = staleness(c, run)
    after_run = execute(c, overrides={"samples": override}, parent="review-probe")
    after = O.read_predictions(c.root / after_run["outputs"][0]["path"])
    record("override_asset_binding", {"run": run, "staleness_after_actual_asset_changed": stale,
           "predictions_before": before, "predictions_after": after})
    assert before != after, "Confirm the overridden asset actually influences this pipeline"
    assert stale, "An intervention must bind the asset files its overridden manifest actually lists"


def test_short_prediction_row_returns_diagnostic(tmp_path):
    c = T.make(tmp_path, "honest")
    code = (c.root / "pipe.py").read_text(encoding="utf-8")
    code += '\nwith open(Path(a.out) / "pred.csv", "a", encoding="utf-8") as f: f.write("e\\n")\n'
    (c.root / "pipe.py").write_text(code, encoding="utf-8")
    run = execute(c)
    try:
        claim = T.bind(c, run, 0.75)
    except Exception as exc:
        record("short_prediction_row", {"type": type(exc).__name__, "message": str(exc)})
        raise
    assert claim["status"] in {"finding", "inconclusive", "error"}


def test_overwide_manifest_row_returns_diagnostic(tmp_path):
    c = asset_project(tmp_path)
    path = c.root / "samples.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] += ",unexpected extra field"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        result = run_check(c)
    except Exception as exc:
        record("overwide_manifest_row", {"type": type(exc).__name__, "message": str(exc)})
        raise
    assert result["exit_code"] != 0
