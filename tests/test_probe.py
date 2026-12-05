"""Probe behaviour against pipelines whose true input use is known by construction."""
import pytest

from research_rigor.probe import intervene, run_probe
from research_rigor.runs import execute


def probe(c, ref="papers.abstract", **kw):
    return run_probe(c, [ref], "ranking", **kw)


def test_leaky_pipeline_detected(make_project):
    assert probe(make_project("leaky"))["result"] == "dependence_detected"


def test_clean_pipeline_no_dependence_with_positive_control(make_project):
    rec = probe(make_project("clean"))
    assert rec["result"] == "no_dependence_observed"
    assert rec["positive_control"]["status"] == "changed"


def test_metric_invariant_change_is_still_detected(make_project):
    # Abstract only breaks ties: Recall@10 is identical, the ranking is not.
    rec = probe(make_project("tiebreak"))
    assert rec["result"] == "dependence_detected"
    changed = [i for i in rec["interventions"] if i["status"] == "changed"]
    assert all(not i["metric_diffs"] for i in changed)  # the metric alone would have missed it


def test_hardcoded_path_is_inconclusive_not_clean(make_project):
    # This pipeline DOES read abstracts, but from a hard-coded path. Without the
    # positive control the probe would wrongly report no dependence.
    rec = probe(make_project("hardcoded"))
    assert rec["result"] == "inconclusive"
    assert any("positive control" in r for r in rec["reasons"])


def test_nondeterministic_pipeline_is_inconclusive(make_project):
    rec = probe(make_project("random"))
    assert rec["result"] == "inconclusive"
    assert "baseline_variation" in rec


def test_failed_run_is_inconclusive(make_project):
    rec = probe(make_project("fails"))
    assert rec["result"] == "inconclusive"
    assert any("baseline" in r for r in rec["reasons"])


def test_label_peeking_detected_and_clean_label_probe_passes(make_project):
    assert probe(make_project("labelpeek"), "qrels.paper_id")["result"] == "dependence_detected"
    rec = probe(make_project("clean"), "qrels.paper_id")
    assert rec["result"] == "no_dependence_observed"
    assert rec["positive_control"]["kind"] == "other_output_changed"  # metrics moved: labels were read


def test_interventions_preserve_rows_ids_and_other_columns():
    rows = [{"id": str(i), "a": f"text {i}", "b": str(i)} for i in range(10)]
    for how in ("permute", "constant"):
        new, changed = intervene(rows, "a", how, seed=3)
        assert [r["id"] for r in new] == [r["id"] for r in rows]
        assert [r["b"] for r in new] == [r["b"] for r in rows]
        assert changed == 10
    perm, _ = intervene(rows, "a", "permute", seed=3)
    assert sorted(r["a"] for r in perm) == sorted(r["a"] for r in rows)  # same values, moved


def test_intervention_on_constant_column_reports_zero_changes():
    rows = [{"id": str(i), "a": "same"} for i in range(5)]
    assert intervene(rows, "a", "permute", seed=0)[1] == 0


def test_cache_written_outside_output_dir_is_not_reported_clean(make_project):
    # The pipeline reads abstracts, but through a disk cache that perturbations never refresh.
    rec = probe(make_project("cached"))
    assert rec["result"] != "no_dependence_observed"


@pytest.mark.xfail(strict=True, reason="known limit in workdir=project: a cache built BEFORE the probe is invisible")
def test_prebuilt_cache_known_limit(make_project):
    c = make_project("cached")
    execute(c)  # builds the cache before probing
    assert probe(c)["result"] != "no_dependence_observed"


def test_isolated_workdir_closes_the_prebuilt_cache_hole(make_project):
    c = make_project("cached")
    execute(c)  # cache now sits in the project folder
    c.data["pipeline"]["workdir"] = "isolated"
    assert probe(c)["result"] == "dependence_detected"


def test_isolated_workdir_exposes_hardcoded_paths(make_project):
    c = make_project("hardcoded")
    c.data["pipeline"]["workdir"] = "isolated"
    rec = probe(c)
    assert rec["result"] == "inconclusive" and "did not complete" in rec["reasons"][0]


def test_run_to_run_noise_is_not_a_positive_control(make_project):
    # elapsed_s changes every run; it must not count as "the intervention reached the program".
    rec = probe(make_project("hardcoded_timed"))
    assert rec["result"] == "inconclusive"
