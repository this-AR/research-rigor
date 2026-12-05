import csv

from research_rigor.profile import profile


def _csv(p, header, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)


def test_profile_flags_proxy_id_constant_and_duplicates(tmp_path):
    rows = [(f"r{i}", i % 5, "x", "approved" if i % 3 else "denied", int(i % 3 != 0), i * 7) for i in range(60)]
    rows.append(rows[0][:1] + ("dup",) + rows[1][2:])  # different id, otherwise a copy... of row 1
    rows[-1] = ("r999",) + rows[1][1:]
    _csv(tmp_path / "d.csv", ["id", "f", "const", "status", "label", "serial"], rows)
    res = profile(tmp_path / "d.csv", id_col="id", label="label")
    assert [p["column"] for p in res["proxy_candidates"]] == ["status"]   # post-outcome field
    flags = {n["column"]: n.get("flag") for n in res["column_notes"]}
    assert flags["const"] == "constant"
    assert flags["serial"] is None  # duplicated row makes it non-unique; not flagged as ID
    assert res["duplicate_rows"] == 1 and res["duplicate_ids"] == 0


def test_profile_does_not_flag_weak_features(tmp_path):
    rows = [(f"r{i}", i % 4, i % 2) for i in range(40)]  # f partially informative only
    _csv(tmp_path / "d.csv", ["id", "f", "label"], [(r[0], r[1], (r[1] + r[0].count("1")) % 2) for r in rows])
    assert profile(tmp_path / "d.csv", id_col="id", label="label")["proxy_candidates"] == []
