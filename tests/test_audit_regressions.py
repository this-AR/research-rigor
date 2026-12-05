"""Regression tests from the independent audit of commit 902478c (AUDIT_REPORT.md).

Each asserts the safe behaviour the audit asked for; expected outcomes are
hand-derived, not taken from research-rigor's own output.
"""
import json
import subprocess
import sys

import pytest

import conftest as F
from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.claims import add_claim, check_claim
from research_rigor.contract import load, validate
from research_rigor.probe import run_probe
from research_rigor.profile import profile
from research_rigor.report import render_markdown
from research_rigor.runs import execute, load_run, output_path
from research_rigor.scan import scan


def evidence(name, value):  # the audit saved observations; the suite only asserts
    pass


def save(c):
    c.path.write_text(json.dumps(c.data, indent=2), encoding="utf-8")
    return load(c.path)


def project(tmp_path, name="clean", *, only_metric=False):
    c = F.make_project.__wrapped__(tmp_path)(name)
    c.data["pipeline"].update(workdir="isolated", scope="full_procedure")
    c.data["required_outputs"][0]["relevance"]["grade_col"] = "grade"
    if only_metric:
        p = c.data["information_policy"]
        p["model_inputs"].append("papers.abstract")
        p["forbidden_model_inputs"] = []
        p["evaluation_inputs"] = []
    return save(c)


def claim(c, run, *, value=1.0, decimals=4):
    obj = {"id": "reported_recall", "output": "primary_recall", "run_id": run["run_id"],
           "artifact": "metrics", "key": "/recall_at_10", "value": value, "decimals": decimals}
    add_claim(c, obj)
    return check_claim(c, obj)


def green_project(tmp_path):
    c = project(tmp_path)
    # Same clean ranker, plus an nDCG that moves with the grades, so the grade probe has a positive control
    # (Recall@10 over 6 papers is always 1.0).
    (c.root / "pipeline.py").write_text(F.PIPELINES["ndcg"], encoding="utf-8")
    run = execute(c)
    assert claim(c, run)["status"] == "pass"
    p = run_probe(c, ["papers.abstract"], "ranking")
    q = run_probe(c, ["qrels.paper_id"], "ranking")
    g = run_probe(c, ["qrels.grade"], "ranking")
    assert p["result"] == q["result"] == g["result"] == "no_dependence_observed"
    assert run_check(c)["exit_code"] == 0
    return c, p, q


def cli(cwd, *args):
    import os
    env = dict(os.environ, RIGOR_ECHO="0", PYTHONPATH=str(F.Path(__file__).parents[1] / "src"))
    return subprocess.run([sys.executable, "-m", "research_rigor.cli", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_control_real_leak_is_detected(tmp_path):
    c = project(tmp_path, "leaky")
    p = run_probe(c, ["papers.abstract"], "ranking")
    evidence("control_real_leak", p)
    assert p["result"] == "dependence_detected"


def test_wrong_output_probe_does_not_clear_primary_output(tmp_path):
    c = project(tmp_path, "leaky")
    source = c.root / "pipeline.py"
    source.write_text(source.read_text(encoding="utf-8") + '''
with open(Path(args.out) / "title_echo.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "prediction"])
    w.writerows((p["paper_id"], p["title"]) for p in papers)
''', encoding="utf-8")
    c.data["pipeline"]["outputs"].append({"id": "title_echo", "path": "title_echo.csv", "format": "predictions_csv"})
    c = save(c)
    assert validate(c) == []
    assert claim(c, execute(c))["status"] == "pass"
    unrelated = run_probe(c, ["papers.abstract"], "title_echo")
    labels = run_probe(c, ["qrels.paper_id"], "ranking")
    result = run_check(c)
    actual = run_probe(c, ["papers.abstract"], "ranking")
    evidence("wrong_output", {"unrelated_probe": unrelated, "label_probe": labels,
                              "check_before_correct_probe": result, "actual_ranking_probe": actual})
    assert unrelated["result"] == "no_dependence_observed"
    assert actual["result"] == "dependence_detected"
    assert result["exit_code"] != 0, "A title-echo probe cleared a genuinely abstract-dependent primary ranking"


@pytest.mark.parametrize("which", ["intervention", "positive_control"])
def test_missing_probe_evidence_invalidates_check(tmp_path, which):
    c, p, _ = green_project(tmp_path)
    selected = p["interventions"][0] if which == "intervention" else p["positive_control"]
    run = load_run(c.root, selected["run_id"])
    path = output_path(c.root, run, "ranking")
    path.unlink()  # our own disposable fixture artifact, no repository changes
    result = run_check(c)
    evidence("missing_" + which, {"deleted": path, "probe": p, "check_after_delete": result})
    assert result["exit_code"] != 0, "Check still passes after the evidence supporting its negative conclusion is deleted"


def test_old_absolute_outputs_cannot_be_attributed_to_new_noop_run(tmp_path):
    c = project(tmp_path, only_metric=True)
    old = execute(c)
    for out in c.data["pipeline"]["outputs"]:
        out["path"] = str(output_path(c.root, old, out["id"]).resolve())
    c.data["pipeline"]["argv"] = ["{python}", "-c", "pass"]
    c = save(c)
    problems = [p.as_dict() for p in validate(c)]
    new = execute(c)
    finding = claim(c, new)
    result = run_check(c)
    new_out = c.root / ".rigor" / "runs" / new["run_id"] / "out"
    evidence("old_outputs", {"validation": problems, "old_run": old, "new_run": new,
                             "new_out_contents": list(new_out.iterdir()), "claim": finding, "check": result})
    assert problems or new["status"] != "complete" or finding["status"] != "pass", "A no-op run received a verified metric from old artifacts outside its empty output directory"


def test_unranked_zero_grade_query_is_in_denominator(tmp_path):
    c = project(tmp_path, only_metric=True)
    F._write_csv(c.root / "data/queries.csv", ["query_id", "text"], [("q1", "graph"), ("q2", "nothing")])
    F._write_csv(c.root / "data/qrels.csv", ["query_id", "paper_id", "grade"], [("q1", "p1", 1), ("q2", "p2", 0)])
    (c.root / "pipeline.py").write_text(F.HEADER + '\nwrite({"q1": ["p1"]})\n', encoding="utf-8")
    c.data["required_outputs"][0].update(k=1, empty_relevance_policy="count_as_zero")
    c = save(c)
    finding = claim(c, execute(c))
    evidence("missing_query", {"hand_calculated_value": 0.5, "population": ["q1", "q2"], "claim": finding})
    assert finding["status"] != "pass", "Reported 1.0 passed although (q1=1 + q2=0) / 2 = 0.5"


@pytest.mark.parametrize("rank", [0, -1, 100])
def test_ranking_positions_are_validated(tmp_path, rank):
    path = tmp_path / "ranking.csv"
    F._write_csv(path, ["query_id", "item_id", "rank"], [("q1", "p1", rank)])
    try:
        ranked = O.read_ranking(path)
    except O.OutputError:
        return
    result = O.recall_at_k(ranked, {"q1": {"p1"}}, k=1, aggregation="macro_by_query", empty_relevance_policy="count_as_zero")
    evidence("invalid_rank_" + str(rank), {"rank_in_file": rank, "parsed": ranked, "metric": result})
    assert False, f"rank={rank} was silently promoted to first place; Recall@1={result['value']}"


def test_display_rounding_cannot_change_metric_identity(tmp_path):
    c = project(tmp_path, only_metric=True)
    c.data["required_outputs"][0]["k"] = 1
    c = save(c)
    run = execute(c)  # source produces Recall@10=1.0, while Recall@1=(.5+1+.5)/3=2/3
    fine = claim(c, run, decimals=4)
    coarse = claim(c, run, decimals=0)
    evidence("rounding", {"declared_recall_at_1": 2 / 3, "recorded_recall_at_10": 1.0,
                          "precise_binding": fine, "coarse_binding": coarse})
    assert fine["status"] == "finding"
    assert coarse["status"] != "pass", "Changing display decimals alone made the wrong metric pass"


def test_unrelated_label_metadata_does_not_cover_label_content(tmp_path):
    c = project(tmp_path, "labelpeek")
    F._write_csv(c.root / "data/qrels.csv", ["query_id", "paper_id", "grade", "batch_note"],
                 [(*r, "x" * (i + 1)) for i, r in enumerate(F.QRELS)])
    source = c.root / "pipeline.py"
    source.write_text(source.read_text(encoding="utf-8") + '''
mp = Path(args.out) / "metrics.json"
m = json.loads(mp.read_text()); m["first_note_length"] = len(qrels[0]["batch_note"])
mp.write_text(json.dumps(m))
''', encoding="utf-8")
    assert claim(c, execute(c))["status"] == "pass"
    run_probe(c, ["papers.abstract"], "ranking")
    unrelated = run_probe(c, ["qrels.batch_note"], "ranking")
    result = run_check(c)
    labels = run_probe(c, ["qrels.paper_id"], "ranking")
    evidence("label_coverage", {"metadata_probe": unrelated, "check_after_metadata_probe": result,
                                "actual_label_probe": labels})
    assert unrelated["result"] == "no_dependence_observed"
    assert labels["result"] == "dependence_detected"
    assert result["exit_code"] != 0, "Changing a bookkeeping field cleared label leakage without perturbing labels"


def test_profile_does_not_forbid_valid_continuous_predictors(tmp_path):
    path = tmp_path / "development.csv"
    F._write_csv(path, ["id", "temperature", "target"],
                 [(str(i), 18.23 + i * 0.127, i % 2) for i in range(40)])
    result = profile(path, id_col="id", label="target")
    evidence("continuous_feature", result)
    flag = next(n for n in result["column_notes"] if n["column"] == "temperature").get("flag", "")
    assert "never a feature" not in flag, "Uniqueness alone cannot rule out a legitimate continuous predictor"


def test_scan_has_no_comparable_columns(tmp_path):
    a, b = tmp_path / "train.csv", tmp_path / "test.csv"
    F._write_csv(a, ["id"], [("a",), ("b",)])
    F._write_csv(b, ["id"], [("c",), ("d",)])
    result = scan(a, b, id_col="id")
    evidence("empty_comparison", result)
    row = next(o for o in result["observations"] if o["check"] == "exact_row_overlap")
    assert not row["applicable"], "All disjoint rows were reported identical after comparing zero columns"


def test_cli_missing_column_is_usage_error_not_traceback(tmp_path):
    c = project(tmp_path)
    proc = cli(c.root, "probe", "--column", "papers.typo", "--output", "ranking")
    evidence("cli_missing_column", {"exit": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    assert proc.returncode == 2 and "Traceback" not in proc.stderr


def test_cli_nonobject_contract_is_usage_error_not_traceback(tmp_path):
    c = project(tmp_path)
    c.path.write_text("[]", encoding="utf-8")
    proc = cli(c.root, "check")
    evidence("cli_contract_type", {"exit": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    assert proc.returncode == 2 and "Traceback" not in proc.stderr


def test_documented_code_directory_is_supported(tmp_path):
    c = project(tmp_path)
    (c.root / "pkg").mkdir()
    (c.root / "pkg/__init__.py").write_text("ANSWER = 42\n", encoding="utf-8")
    c.data["pipeline"]["code"].append("pkg")
    c = save(c)
    errors = [p.as_dict() for p in validate(c)]
    proc = cli(c.root, "run")
    evidence("code_directory", {"validation": errors, "exit": proc.returncode, "stderr": proc.stderr})
    assert not errors and proc.returncode == 0, "Documented code-folder declaration is rejected and run cannot hash directories"


def test_report_omits_private_ids_in_parser_errors(tmp_path):
    c = project(tmp_path, only_metric=True)
    marker = "SYNTHETIC_PRIVATE_PATIENT_8123"
    source = c.root / "pipeline.py"
    source.write_text(F.HEADER + f'''
out = Path(args.out)
(out / "ranking.csv").write_text("query_id,item_id,rank\\n{marker},p1,1\\n{marker},p1,2\\n")
(out / "metrics.json").write_text('{{"recall_at_10": 1.0}}')
''', encoding="utf-8")
    finding = claim(c, execute(c))
    report = render_markdown(run_check(c))
    evidence("report_private_id", {"synthetic_id": marker, "finding": finding, "report": report})
    assert marker not in report, "The shareable report copied a raw patient/query ID from a parser exception"


def test_missing_split_does_not_pass_contract_validation(tmp_path):
    c = project(tmp_path, only_metric=True)
    del c.data["required_outputs"][0]["split"]
    c = save(c)
    errors = [p.as_dict() for p in validate(c)]
    claim(c, execute(c))
    result = run_check(c)
    evidence("missing_split", {"validation": errors, "check": result})
    assert result["exit_code"] != 0, "No split was declared, but the fully-defined-metric check passed"


def test_inference_only_scope_survives_into_shared_report(tmp_path):
    c = project(tmp_path)
    c.data["pipeline"]["scope"] = "inference_only"
    c = save(c)
    claim(c, execute(c))
    run_probe(c, ["papers.abstract"], "ranking")
    run_probe(c, ["qrels.paper_id"], "ranking")
    result = run_check(c)
    report = render_markdown(result)
    evidence("inference_scope", {"declared_scope": "inference_only", "check": result, "report": report})
    assert "inference_only" in report or "training was not" in report or "fitting was not" in report


def test_control_changed_baseline_evidence_is_rejected(tmp_path):
    c, p, _ = green_project(tmp_path)
    baseline = load_run(c.root, p["baseline_runs"][0])
    output_path(c.root, baseline, "ranking").unlink()
    result = run_check(c)
    evidence("control_missing_baseline", result)
    assert result["exit_code"] != 0


def test_label_input_without_known_label_columns_is_inconclusive(make_project):
    c = make_project("clean")
    c.data["required_outputs"][0]["relevance"]["input"] = "queries"  # qrels no longer named as labels
    c = save(c)
    res = run_check(c)
    f = [x for x in res["findings"] if x["rule"] == "LABEL-USE" and x["subject"] == "qrels"]
    assert f and f[0]["status"] == "inconclusive"


def test_explicit_query_population_counts_unjudged_queries(make_project):
    c = make_project("clean")
    c.data["required_outputs"][0].update(k=10, empty_relevance_policy="count_as_zero",
                                         query_population={"input": "queries", "column": "query_id"})
    F._write_csv(c.root / "data/queries.csv", ["query_id", "text"],
                 list(F.QUERIES) + [("q4", "unjudged query")])
    c = save(c)
    run = execute(c)
    # pipeline averages over its 3 judged queries (=1.0); the declared population has 4 -> 0.75
    f = claim(c, run, value=1.0)
    assert f["status"] == "finding" and f["evidence"]["recomputed"]["value"] == 0.75


def test_declared_grade_column_is_covered_by_label_checks(tmp_path):
    """Release follow-up: a ranker that reads only the grades must not pass on item-ID evidence."""
    c = project(tmp_path)
    (c.root / "pipeline.py").write_text(F.HEADER + '''
max_grade = {}
for row in qrels:
    qid = row["query_id"]
    max_grade[qid] = max(float(row["grade"]), max_grade.get(qid, 0.0))
write({q["query_id"]: [p["paper_id"] for p in sorted(
    papers, key=lambda p: ((1 if max_grade.get(q["query_id"], 0) > 1 else -1)
                           * overlap(q["text"], p["title"]), p["paper_id"]))]
       for q in queries})
''', encoding="utf-8")
    assert validate(c) == []
    assert claim(c, execute(c))["status"] == "pass"
    assert run_probe(c, ["papers.abstract"], "ranking")["result"] == "no_dependence_observed"
    assert run_probe(c, ["qrels.paper_id"], "ranking")["result"] == "no_dependence_observed"
    assert run_check(c)["exit_code"] == 3  # grade evidence missing: incomplete, not satisfied
    assert run_probe(c, ["qrels.grade"], "ranking")["result"] == "dependence_detected"
    assert run_check(c)["exit_code"] == 1
