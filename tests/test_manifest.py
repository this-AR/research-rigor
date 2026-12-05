"""Role-aware sample manifests. Expected outcomes are derived by hand from the fixtures."""
import json

import pytest

from research_rigor.contract import load, validate
from research_rigor.manifest import check_manifests
from research_rigor.runs import RunError, execute, staleness

# Biometric layout: subjects A/B train the model; C/D are enrolled (gallery) and queried (probe).
ROWS = [  # sample_id, role, subject, parent, path
    ("s1", "train", "A", "", "img/s1.png"),
    ("s2", "train", "B", "", "img/s2.png"),
    ("s3", "gallery", "C", "", "img/s3.png"),
    ("s4", "probe", "C", "", "img/s4.png"),
    ("s5", "gallery", "D", "", "img/s5.png"),
    ("s6", "probe", "D", "", "img/s6.png"),
]
RULES = [{"roles": ["train", "gallery"], "column": "subject"},
         {"roles": ["train", "probe"], "column": "subject"},
         {"roles": ["train", "probe"], "lineage": True}]


def make(tmp_path, rows=ROWS, rules=RULES, *, hashes=False, pipeline=None):
    root = tmp_path / "proj"
    (root / "rigor").mkdir(parents=True)
    (root / "img").mkdir()
    for sid, *_ , path in rows:
        (root / path).write_bytes(f"pixels of {sid}".encode())
    head = "sample_id,role,subject,parent,path" + (",sha256" if hashes else "")
    lines = [head]
    for r in rows:
        line = ",".join(r)
        if hashes:
            import hashlib
            line += "," + hashlib.sha256((root / r[4]).read_bytes()).hexdigest()
        lines.append(line)
    (root / "samples.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    m = {"input": "samples", "sample_id": "sample_id", "role": "role", "roles": ["train", "gallery", "probe"],
         "parent_col": "parent", "asset_col": "path", "disjoint": rules}
    if hashes:
        m["asset_sha256_col"] = "sha256"
    data = {"schema_version": "0.1", "experiment_id": "bio", "question": "q", "task": "other",
            "analysis_intent": "exploratory", "prior_exposure": {"final_outcomes_seen": "no"},
            "inputs": [{"id": "samples", "path": "samples.csv", "row_id": "sample_id"}],
            "information_policy": {"model_inputs": ["samples.path"],
                                   "join_keys": ["samples.role", "samples.subject", "samples.parent"]},
            "manifests": [m], "required_outputs": []}
    if pipeline:
        data["pipeline"] = pipeline
    (root / "rigor/contract.json").write_text(json.dumps(data), encoding="utf-8")
    return load(root / "rigor/contract.json")


def by(findings, rule, status=None):
    return [f for f in findings if f["rule"] == rule and (status is None or f["status"] == status)]


def test_gallery_probe_identity_overlap_is_valid_when_training_subjects_are_unseen(tmp_path):
    c = make(tmp_path)
    assert [p for p in validate(c) if p.kind == "error"] == []
    f = check_manifests(c)
    assert {x["status"] for x in f} == {"pass"}
    assert len(by(f, "SPLIT", "pass")) == 3 and len(by(f, "ASSET", "pass")) == 1


def test_training_subject_in_probe_set_is_a_finding(tmp_path):
    rows = ROWS + [("s7", "probe", "B", "", "img/s7.png")]
    f = by(check_manifests(make(tmp_path, rows)), "SPLIT", "finding")
    assert len(f) == 1 and "train / probe disjoint by subject" in f[0]["subject"]
    assert "1 subject values" in f[0]["observation"] and "line" in f[0]["observation"]
    assert " B" not in f[0]["observation"]  # counts and line numbers, never raw ids


def test_crop_of_a_training_image_in_probe_is_caught_through_lineage(tmp_path):
    rows = ROWS + [("s7", "probe", "E", "s1", "img/s7.png")]  # a crop of s1, relabelled as a new subject
    f = by(check_manifests(make(tmp_path, rows)), "SPLIT", "finding")
    assert [x["subject"] for x in f] == ["manifest samples: train / probe disjoint by lineage"]


def test_byte_identical_copy_across_disjoint_roles_is_caught_without_lineage(tmp_path):
    c = make(tmp_path, ROWS + [("s7", "probe", "E", "", "img/s7.png")])
    (c.root / "img/s7.png").write_bytes((c.root / "img/s1.png").read_bytes())
    f = by(check_manifests(c), "SPLIT", "finding")
    assert len(f) == 2 and all("asset bytes" in x["subject"] for x in f)  # one per train/probe rule


def test_missing_group_value_is_inconclusive_not_a_pass(tmp_path):
    rows = [r if r[0] != "s4" else ("s4", "probe", "", "", "img/s4.png") for r in ROWS]
    f = check_manifests(make(tmp_path, rows))
    assert len(by(f, "SPLIT", "inconclusive")) == 1
    assert len(by(f, "SPLIT", "pass")) == 2  # train/gallery by subject and train/probe by lineage still pass


def test_missing_and_changed_assets_are_findings(tmp_path):
    c = make(tmp_path, hashes=True)
    assert by(check_manifests(c), "ASSET", "pass")
    (c.root / "img/s3.png").write_bytes(b"edited")
    (c.root / "img/s5.png").unlink()
    f = by(check_manifests(c), "ASSET", "finding")
    assert len(f) == 2
    assert any("missing" in x["observation"] for x in f) and any("no longer match" in x["observation"] for x in f)


def test_duplicate_ids_and_unknown_roles_are_findings(tmp_path):
    rows = ROWS + [("s1", "train", "A", "", "img/s1b.png"), ("s8", "enrol", "C", "", "img/s8.png")]
    f = by(check_manifests(make(tmp_path, rows)), "MANIFEST", "finding")
    assert len(f) == 2


def test_contract_validates_manifest_rules(tmp_path):
    c = make(tmp_path, rules=[{"roles": ["train", "test"], "column": "subject"},
                              {"roles": ["train", "probe"], "column": "subject", "lineage": True},
                              {"roles": ["train", "probe"], "column": "nope"}])
    paths = [p.path for p in validate(c) if p.kind == "error"]
    assert "manifests[0].disjoint[0].roles" in paths
    assert "manifests[0].disjoint[1]" in paths
    assert "manifests[0].disjoint[2].column" in paths


PIPE = {"workdir": "isolated", "code": ["score.py"],
        "argv": ["{python}", "score.py", "{input:samples}", "{dep:model/weights.bin}", "{out}"],
        "dependencies": ["model/weights.bin"],
        "outputs": [{"id": "scores", "path": "scores.csv", "format": "predictions_csv"}]}
SCORE = '''import sys, csv, pathlib
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
w = pathlib.Path(sys.argv[2]).read_bytes()
with open(pathlib.Path(sys.argv[3]) / "scores.csv", "w", encoding="utf-8") as f:
    f.write("id,prediction\\n" + "".join(f"{r['sample_id']},{len(w)}\\n" for r in rows))
'''


def scored(tmp_path):
    c = make(tmp_path, pipeline=PIPE)
    (c.root / "model").mkdir()
    (c.root / "model/weights.bin").write_bytes(b"v1")
    (c.root / "score.py").write_text(SCORE, encoding="utf-8")
    run = execute(c)
    assert run["status"] == "complete", run["incomplete_reasons"]
    assert staleness(c, run) == []
    return c, run


def test_changed_image_makes_the_run_stale(tmp_path):
    c, run = scored(tmp_path)
    (c.root / "img/s4.png").write_bytes(b"retouched")
    assert staleness(c, run) == ["asset files listed in manifest samples changed since the run"]


def test_changed_checkpoint_makes_the_run_stale(tmp_path):
    c, run = scored(tmp_path)
    (c.root / "model/weights.bin").write_bytes(b"v2")
    assert staleness(c, run) == ["dependency model/weights.bin changed since the run"]


def test_undeclared_dependency_placeholder_is_refused(tmp_path):
    c, _ = scored(tmp_path)
    c.data["pipeline"]["argv"][3] = "{dep:model/other.bin}"
    with pytest.raises(RunError, match="not in pipeline.dependencies"):
        execute(c)
