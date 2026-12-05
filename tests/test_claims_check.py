"""Claim binding, metric identity, staleness and the overall verdict."""
import json

from research_rigor import cli
from research_rigor.check import run_check
from research_rigor.claims import add_claim, check_claim
from research_rigor.outputs import recall_at_k
from research_rigor.probe import run_probe
from research_rigor.runs import execute


def bind(c, run, key="/recall_at_10", value=1.0, cid="c1"):
    claim = {"id": cid, "output": "primary_recall", "run_id": run["run_id"], "artifact": "metrics",
             "key": key, "value": value, "decimals": 3}
    add_claim(c, claim)
    return claim


def test_recall_at_k_by_hand():
    ranking = {"q1": ["a", "b", "c"], "q2": ["d"]}
    rel = {"q1": {"a", "c", "x"}, "q2": set(), "q3": {"y"}}
    # q1: 1 of 3 in top 2; q2 has no relevant items; q3 has relevance but no ranking (scores 0).
    r = recall_at_k(ranking, rel, k=2, aggregation="macro_by_query", empty_relevance_policy="exclude_and_count")
    assert abs(r["value"] - (1 / 3 + 0) / 2) < 1e-12
    assert (r["n_excluded_empty_relevance"], r["n_unranked_with_relevance"]) == (1, 1)
    r = recall_at_k(ranking, rel, k=2, aggregation="micro", empty_relevance_policy="exclude_and_count")
    assert r["value"] == 1 / 4
    r = recall_at_k(ranking, rel, k=2, aggregation="macro_by_query", empty_relevance_policy="count_as_zero")
    assert abs(r["value"] - (1 / 3) / 3) < 1e-12


def test_correct_claim_passes(make_project):
    c = make_project("clean")
    run = execute(c)
    assert check_claim(c, bind(c, run))["status"] == "pass"


def test_numeric_coincidence_does_not_pass(make_project):
    # The run really recorded 0.9, but under a training key; the declared metric is 1.0.
    c = make_project("twonumbers")
    run = execute(c)
    f = check_claim(c, bind(c, run, key="/training_recall", value=0.9))
    assert f["status"] == "finding" and "not the declared metric" in f["observation"]


def test_wrong_definition_is_caught(make_project):
    # The pipeline writes Recall@10 but the contract declares k=1.
    c = make_project("clean")
    c.data["required_outputs"][0]["k"] = 1
    (c.path).write_text(json.dumps(c.data), encoding="utf-8")
    run = execute(c)
    assert check_claim(c, bind(c, run))["status"] == "finding"


def test_misreported_value_is_caught(make_project):
    c = make_project("clean")
    run = execute(c)
    assert check_claim(c, bind(c, run, value=0.95))["status"] == "finding"


def test_mismatch_names_the_key_that_holds_the_reported_value(make_project):
    c = make_project("twonumbers")  # writes training_recall = 0.9 next to recall_at_10
    f = check_claim(c, bind(c, execute(c), value=0.9))
    assert f["status"] == "finding" and "/training_recall" in f["observation"]


def test_input_change_makes_claim_stale(make_project):
    c = make_project("clean")
    run = execute(c)
    bind(c, run)
    p = c.root / "data/papers.csv"
    p.write_text(p.read_text(encoding="utf-8") + "p7,new paper,new abstract\n", encoding="utf-8")
    f = check_claim(c, bind(c, run))
    assert f["status"] == "stale" and "input papers changed" in f["observation"]


def test_edited_output_makes_claim_stale(make_project):
    c = make_project("clean")
    run = execute(c)
    metrics = c.root / [o for o in run["outputs"] if o["id"] == "metrics"][0]["path"]
    metrics.write_text(json.dumps({"recall_at_10": 0.99}), encoding="utf-8")
    assert check_claim(c, bind(c, run, value=0.99))["status"] == "stale"


def test_claim_from_failed_run_is_a_finding(make_project):
    c = make_project("fails")
    run = execute(c)
    assert run["status"] == "incomplete"
    assert check_claim(c, bind(c, run))["status"] == "finding"


def test_claim_from_probe_run_is_a_finding(make_project):
    c = make_project("clean")
    rec = run_probe(c, ["papers.abstract"], "ranking")
    probe_run = rec["interventions"][0]["run_id"]
    f = check_claim(c, bind(c, {"run_id": probe_run}))
    assert f["status"] == "finding" and "modified inputs" in f["observation"]


def test_verdicts_and_exit_codes(make_project):
    clean = make_project("clean")
    assert run_check(clean)["exit_code"] == 3          # nothing probed or claimed yet
    run = execute(clean)
    bind(clean, run)
    run_probe(clean, ["papers.abstract"], "ranking")
    run_probe(clean, ["qrels.paper_id"], "ranking")
    res = run_check(clean)
    assert res["exit_code"] == 0, res["findings"]
    assert cli.main(["check", "--contract", str(clean.path)]) == 0

    leaky = make_project("leaky")
    bind(leaky, execute(leaky))
    run_probe(leaky, ["papers.abstract"], "ranking")
    run_probe(leaky, ["qrels.paper_id"], "ranking")
    assert run_check(leaky)["exit_code"] == 1


def test_contract_change_makes_probe_stale(make_project):
    c = make_project("clean")
    run_probe(c, ["papers.abstract"], "ranking")
    c.data["question"] = "A different question"
    c.path.write_text(json.dumps(c.data), encoding="utf-8")
    from research_rigor.contract import load
    res = run_check(load(c.path))
    statuses = {f["subject"]: f["status"] for f in res["findings"] if f["rule"] == "INPUT-USE"}
    assert statuses["papers.abstract -> ranking"] == "stale"


def test_report_has_no_absolute_paths(make_project, tmp_path):
    from research_rigor.report import render_markdown
    c = make_project("leaky")
    bind(c, execute(c))
    run_probe(c, ["papers.abstract"], "ranking")
    text = render_markdown(run_check(c))
    assert str(tmp_path) not in text and str(tmp_path).replace("\\", "/") not in text
    assert "VIOLATION" in text


def test_claim_cli_rejects_typos_and_git_bash_mangled_keys(make_project):
    c = make_project("clean")
    run = execute(c)
    base = ["claim", "--contract", str(c.path), "--id", "c1", "--output", "primary_recall", "--run",
            run["run_id"], "--artifact", "metrics", "--value", "1.0"]
    assert cli.main(base + ["--key", "C:/Program Files/Git/recall_at_10"]) == 2
    assert cli.main(base + ["--key", "recal_at_10"]) == 2          # typo: nothing recorded
    assert not (c.root / "rigor/claims.json").exists()
    assert cli.main(base + ["--key", "recall_at_10"]) == 0         # no leading slash needed
    assert any(f["rule"] == "CLAIM-BINDING" and f["status"] == "pass" for f in run_check(c)["findings"])


def test_probe_exit_codes(make_project):
    assert cli.main(["probe", "--contract", str(make_project("leaky").path), "--column", "papers.abstract",
                     "--output", "ranking"]) == 1
    assert cli.main(["probe", "--contract", str(make_project("random").path), "--column", "papers.abstract",
                     "--output", "ranking"]) == 3


def test_ndcg_by_hand():
    from research_rigor.outputs import ndcg_at_k
    rel = {"q1": {"a": 3.0, "b": 1.0, "c": 2.0}}
    ranking = {"q1": ["b", "x", "a"]}
    kw = dict(k=3, aggregation="macro_by_query", empty_relevance_policy="exclude_and_count")
    # linear: DCG = 1/log2(2) + 3/log2(4) = 2.5 ; IDCG = 3 + 2/log2(3) + 1/2
    assert abs(ndcg_at_k(ranking, rel, gain="linear", **kw)["value"] - 2.5 / (3.5 + 2 / 1.5849625007211562)) < 1e-12
    # exponential: DCG = 1 + 7/2 = 4.5 ; IDCG = 7 + 3/log2(3) + 1/2
    assert abs(ndcg_at_k(ranking, rel, gain="exponential", **kw)["value"] - 4.5 / (7.5 + 3 / 1.5849625007211562)) < 1e-12


def test_zero_grade_rows_are_not_relevant():
    import csv, tempfile, pathlib
    from research_rigor.outputs import read_relevance
    p = pathlib.Path(tempfile.mkdtemp()) / "qrels.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["q", "d", "g"], ["q1", "a", "1"], ["q1", "b", "0"]])
    assert read_relevance(p, "q", "d", "g") == {"q1": {"a"}}


def _ndcg_contract(gain):
    from conftest import contract_dict
    ro = dict(contract_dict()["required_outputs"][0], id="primary_ndcg", metric="ndcg_at_k", gain=gain,
              relevance={"input": "qrels", "query_col": "query_id", "item_col": "paper_id", "grade_col": "grade"})
    return {"required_outputs": [ro]}


def test_ndcg_claim_passes_with_matching_gain_and_fails_with_wrong_gain(make_project):
    for gain, expected in (("linear", "pass"), ("exponential", "finding")):
        c = make_project("ndcg", **_ndcg_contract(gain))
        run = execute(c)
        recorded = json.loads((c.root / [o for o in run["outputs"] if o["id"] == "metrics"][0]["path"])
                              .read_text())["ndcg_at_10"]
        claim = {"id": "n", "output": "primary_ndcg", "run_id": run["run_id"], "artifact": "metrics",
                 "key": "/ndcg_at_10", "value": recorded, "decimals": 4}
        assert recorded < 0.99  # an imperfect ranking, or gain choice could not matter
        assert check_claim(c, claim)["status"] == expected, gain
