"""Pair probes must preserve sample identity and invalidate older score-only evidence."""
import json

import pytest

import test_verification as V
from research_rigor import outputs as O
from research_rigor.check import run_check
from research_rigor.probe import run_probe
from research_rigor.runs import execute


@pytest.mark.parametrize("version", [None, O.PAIR_COMPARISON_VERSION + 1])
def test_pair_probe_with_unknown_comparison_version_is_stale(tmp_path, version):
    c = V.make(tmp_path, "honest")
    assert V.bind(c, execute(c), 0.0)["status"] == "pass"
    probe = run_probe(c, ["pairs.relation"], "scores")
    assert probe["pair_comparison_version"] == O.PAIR_COMPARISON_VERSION
    assert run_check(c)["exit_code"] == 0

    if version is None:
        del probe["pair_comparison_version"]
    else:
        probe["pair_comparison_version"] = version
    path = c.root / ".rigor/probes" / probe["probe_id"] / "probe.json"
    path.write_text(json.dumps(probe), encoding="utf-8")

    checked = run_check(c)
    labels = [f for f in checked["findings"] if f["rule"] == "LABEL-USE"]
    assert checked["exit_code"] == 3
    assert labels and all(f["status"] == "stale" for f in labels)
    assert "sample-identity" in labels[0]["observation"]


def test_pair_orientation_is_equivalent_but_different_samples_are_not(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("pair_id,sample_a,sample_b,score\np1,s1,s2,0.7\n", encoding="utf-8")
    b.write_text("pair_id,sample_a,sample_b,score\np1,s2,s1,0.7\n", encoding="utf-8")
    original = O.read_output(a, "pair_scores_csv")
    reversed_pair = O.read_output(b, "pair_scores_csv")
    assert O.compare_outputs(original, reversed_pair, "pair_scores_csv")["n_changed"] == 0

    b.write_text("pair_id,sample_a,sample_b,score\np1,s1,s3,0.7\n", encoding="utf-8")
    different_pair = O.read_output(b, "pair_scores_csv")
    assert O.compare_outputs(original, different_pair, "pair_scores_csv")["n_changed"] == 1
