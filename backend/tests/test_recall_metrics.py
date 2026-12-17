import math

import pytest

from backend.ml.training.metrics import compute_metrics, find_best_threshold


def test_recall_caps_include_boundaries_without_splitting_ties():
    scores = [.95, .85, .75, .65, .55] + [.9] + [.8]*4 + [.7]*5 + [.55]*90
    labels = [1]*5 + [0]*100
    m = compute_metrics(scores, labels, .82)
    assert m.recall == .4
    assert m.f2 == pytest.approx(10/23)
    assert m.recall_at_fpr_1pct == .4
    assert m.recall_at_fpr_5pct == .6
    assert m.recall_at_fpr_10pct == .8
    assert find_best_threshold(scores, labels)[1].recall_at_fpr_5pct == .6
    assert "recall @ 10% FPR" in m.format()


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_has_no_defined_roc_operating_points(label):
    m = compute_metrics([.1, .2], [label, label])
    assert m.f2 == 0
    for pct in (1, 5, 10):
        assert math.isnan(m.to_dict()[f"recall_at_fpr_{pct}pct"])
