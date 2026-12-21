import numpy as np
import pytest

from backend.ml.evaluation.nested_thresholds import cutoff, rates, select, split


@pytest.mark.parametrize("cap", [1, 5, 10, 20])
def test_tied_scores_and_per_fold_budget(cap):
    rng = np.random.default_rng(42)
    y = np.arange(800) % 2
    fold = np.arange(800) // 200
    scores = rng.integers(0, 51, size=800)/50
    for bins in (fold, fold*0):
        def objective(c, bins=bins):
            d = scores >= c
            for b in set(bins):
                n = (bins == b) & (y == 0)
                if 100 * sum(d[n]) > cap * sum(n):
                    return (-1, 0)
            return sum(y[d]), -sum(1-y[d])
        assert objective(cutoff(y,scores,bins,cap)) == max(
            objective(t) for t in np.r_[scores,2.0])


def test_nested_identity_and_repeatability():
    y = np.arange(400)%2
    x = np.random.default_rng(12).random((400,2))
    g = np.arange(400)//20
    outer = split(y,g,5)
    for k in range(5):
        dev = outer != k
        policies,inner = select(x[dev],y[dev],g[dev])
        assert not set(g[dev]) & set(g[~dev])
        assert sum(len(set(g[dev][inner==j])) for j in range(4)) == 16
        assert policies == select(x[dev],y[dev],g[dev])[0]
        for (rule,cap,m),p in policies.items():
            if rule == "robust":
                assert p.threshold >= policies["pooled",cap,m].threshold


def test_metrics_and_no_feasible_detection():
    assert cutoff(np.array([1,0]),np.ones(2),np.zeros(2),5)>1
    result = rates(np.array([2,1,3,9]))
    assert result == dict(recall=.4, precision=2/3, f2=10/23, fpr=.1)
