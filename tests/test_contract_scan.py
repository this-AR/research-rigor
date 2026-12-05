"""Contract validation and exact structural scanning."""
import csv
import json

from research_rigor.contract import load, validate
from research_rigor.scan import scan

from conftest import contract_dict


def problems(make_project, **over):
    c = make_project("clean", **over)
    return [(p.path, p.kind) for p in validate(c)]


def test_valid_contract_has_no_problems(make_project):
    assert problems(make_project) == []


def test_confirmatory_after_seeing_outcomes_is_an_error(make_project):
    ps = problems(make_project, analysis_intent="confirmatory", prior_exposure={"final_outcomes_seen": "unknown"})
    assert ("analysis_intent", "error") in ps


def test_column_both_allowed_and_forbidden(make_project):
    pol = contract_dict()["information_policy"]
    pol["forbidden_model_inputs"] = ["papers.title"]
    assert ("information_policy", "error") in problems(make_project, information_policy=pol)


def test_metric_name_alone_is_not_a_definition(make_project):
    ps = problems(make_project, required_outputs=[{"id": "r", "metric": "recall_at_k"}])
    assert ("required_outputs[0].k", "missing") in ps
    assert ("required_outputs[0].empty_relevance_policy", "missing") in ps


def test_unknown_column_is_an_error(make_project):
    pol = contract_dict()["information_policy"]
    pol["forbidden_model_inputs"] = ["papers.keywords"]
    assert ("information_policy.forbidden_model_inputs[0]", "error") in problems(make_project, information_policy=pol)


def test_labels_cannot_also_be_model_inputs(make_project):
    pol = contract_dict()["information_policy"]
    pol["model_inputs"] = ["papers.title", "qrels.paper_id"]
    assert ("information_policy.evaluation_inputs[0]", "error") in problems(make_project, information_policy=pol)


def _csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def test_scan_finds_one_rare_duplicate_exactly(tmp_path):
    # One shared row among 60k rows: a sampled check would usually miss it; scan must not.
    _csv(tmp_path / "a.csv", ["id", "x", "subject"], [(f"a{i}", i, f"s{i % 500}") for i in range(60_000)])
    _csv(tmp_path / "b.csv", ["id", "x", "subject"],
         [(f"b{i}", 10_000_000 + i, f"t{i}") for i in range(59_999)] + [("b-dup", 12_345, "s345")])
    res = scan(tmp_path / "a.csv", tmp_path / "b.csv", id_col="id", group_col="subject")
    obs = {o["check"]: o["count"] for o in res["observations"]}
    assert obs["exact_row_overlap"] == 1
    assert obs["id_overlap"] == 0
    assert obs["group_overlap"] == 1  # the duplicate row's subject


def test_scan_group_overlap_is_an_observation_not_a_verdict(tmp_path):
    _csv(tmp_path / "gallery.csv", ["img", "person"], [("g1", "alice"), ("g2", "bob")])
    _csv(tmp_path / "probe.csv", ["img", "person"], [("p1", "alice"), ("p2", "carol")])
    res = scan(tmp_path / "gallery.csv", tmp_path / "probe.csv", id_col="img", group_col="person")
    assert {o["check"]: o["count"] for o in res["observations"]}["group_overlap"] == 1
    assert "depends on the declared task" in res["judgment_needed"][0]
    assert "status" not in res  # scan never declares the split invalid by itself


def test_unclassified_model_input_column_is_reported(make_project):
    c = make_project("clean")
    p = c.root / "data/papers.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    lines = [lines[0] + ",full_text"] + [l + ",copy" for l in lines[1:]]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ps = [(x.path, x.kind, x.message) for x in validate(c)]
    assert any("full_text" in m and k == "missing" for _, k, m in ps)


def test_init_template_reports_what_is_missing(tmp_path):
    from research_rigor import cli
    assert cli.main(["init", "--root", str(tmp_path), "--experiment-id", "x", "--question", "q"]) == 0
    c = load(tmp_path / "rigor/contract.json")
    kinds = {(p.path, p.kind) for p in validate(c)}
    assert ("pipeline", "missing") in kinds
    assert all(k == "missing" for _, k in kinds)  # a fresh template has gaps, not errors


def test_enumerated_values_are_validated(make_project):
    ro = contract_dict()["required_outputs"]
    ro[0]["split"] = "test-ish"
    assert ("required_outputs[0].split", "error") in problems(make_project, required_outputs=ro)
