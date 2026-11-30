"""Metric arithmetic of the CrossVul evaluator, on synthetic pairs (no dataset)."""

import zipfile
from types import SimpleNamespace

import pytest

from backend.ml.evaluation.crossvul_eval import load_tasks, summarize


def _pair(name, cwe="CWE-78"):
    return {"cwe": cwe, "bad": SimpleNamespace(filename=f"bad_{name}"),
            "good": SimpleNamespace(filename=f"good_{name}")}


def _result(count, cwes=()):
    return {"rules": {"count": count, "score": min(1.0, count * 0.7), "cwes": list(cwes)}}


def test_pair_outcomes_and_file_metrics():
    pairs = [_pair("a"), _pair("b"), _pair("c"), _pair("d")]
    results = {
        "bad_a": _result(1, ["CWE-78"]), "good_a": _result(0),           # bad only, same CWE fixed
        "bad_b": _result(2, ["CWE-89"]), "good_b": _result(1, ["CWE-89"]),  # both, fix removed one
        "bad_c": _result(0), "good_c": _result(1),                       # good only
        "bad_d": _result(0), "good_d": _result(0),                       # neither
    }

    out = summarize(pairs, results, "rules")

    pair = out["pair_level"]
    assert (pair["bad_only"], pair["good_only"], pair["both"], pair["neither"]) == (1, 1, 1, 1)
    assert pair["net_discrimination"] == 0.0
    assert pair["fix_removed_finding"] == 2 and pair["fix_added_finding"] == 1
    assert pair["fix_removed_same_cwe"] == 1 and pair["bad_has_same_cwe"] == 1

    files = out["file_level"]
    assert (files["flagged_bad"], files["flagged_good"]) == (2, 2)
    assert files["precision"] == pytest.approx(0.5)
    assert files["recall"] == pytest.approx(0.5)


def test_a_detector_that_only_fires_on_vulnerable_versions_is_perfect():
    pairs = [_pair(str(i)) for i in range(5)]
    results = {}
    for i in range(5):
        results[f"bad_{i}"] = _result(1, ["CWE-78"])
        results[f"good_{i}"] = _result(0)

    out = summarize(pairs, results, "rules")

    assert out["file_level"]["precision"] == 1.0
    assert out["file_level"]["recall"] == 1.0
    assert out["file_level"]["pr_auc"] == pytest.approx(1.0)
    assert out["pair_level"]["net_discrimination"] == 1.0


def test_loader_pairs_files_maps_languages_and_skips_the_rest(tmp_path):
    archive = tmp_path / "d.zip"
    with zipfile.ZipFile(archive, "w") as z:
        base = "dataset_final_sorted"
        z.writestr(f"{base}/CWE-78/php/bad_1_0", "<?php system($_GET['c']);")
        z.writestr(f"{base}/CWE-78/php/good_1_0", "<?php system('ls');")
        z.writestr(f"{base}/CWE-79/rb/bad_2_0", "x")            # no good twin
        z.writestr(f"{base}/CWE-79/scala/bad_3_0", "x")         # unsupported language
        z.writestr(f"{base}/CWE-79/scala/good_3_0", "x")
        z.writestr(f"{base}/metadata.json", "[]")

    pairs, tasks, skipped = load_tasks(archive, None)

    assert [(p["language"], p["cwe"]) for p in pairs] == [("php", "CWE-78")]
    assert [t[1] for t in tasks] == ["php", "php"]
    assert skipped["unpaired"] == 1


def test_changed_lines_marks_deleted_replaced_and_insertion_points():
    from backend.ml.evaluation.crossvul_eval import changed_lines

    before = "a\nb\nc\nd\ne\n"
    after = "a\nB\nc\ne\nf\n"          # b replaced, d deleted, f appended

    assert changed_lines(before, after) == {2, 4, 5}
    assert changed_lines("x\ny\n", "x\ncheck()\ny\n") == {1}   # insertion after line 1
    assert changed_lines("same\n", "same\n") == set()


def test_line_level_counts_findings_on_changed_lines():
    pair = _pair("a")
    pair["changed"] = {3}
    pair["bad_lines"] = 10
    results = {
        "bad_a": {"rules": {"count": 2, "score": 1.0, "cwes": ["CWE-78"], "lines": [(3, "CWE-78"), (7, "CWE-79")]}},
        "good_a": _result(0),
    }

    line = summarize([pair], results, "rules")["line_level"]

    assert line["pairs_located"] == 1 and line["pairs_located_same_cwe"] == 1
    assert line["line_precision"] == pytest.approx(0.5)
    assert line["chance_line_precision"] == pytest.approx(0.1)
