import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from backend.ml.evaluation.ensemble import Policy, align, optimal
from backend.ml.evaluation.validation_ensemble import bootstrap_ap, partitions, tune


def test_alignment():
    a = dict(function_id="a", label=1, split="valid", probability=.7)
    b = dict(a, function_id="b", label=0, probability=.1)
    assert align([a,b],[b,a])[2].tolist() == [[.7,.7],[.1,.1]]
    for rows in ([a,a],[a],[a,dict(b,label=1)],[a,dict(b,split="train")],
                 [a,dict(b,probability=np.nan)]):
        with pytest.raises(ValueError):
            align([a,b],rows)


def test_methods():
    x = np.array([[.8,.1],[.1,.4],[.8,.4],[0,0]])
    for method,expected in [("or",[1,1,1,0]),("and",[0,0,1,0])]:
        assert np.array_equal(Policy(method,.4,ratio=2).predict(x),expected)
    assert np.allclose(Policy("weighted",weight=.25).score(x),x@[.25,.75])
    assert np.array_equal(Policy("max").score(x),x.max(1))
    assert Policy("stack",coefficients=(0,0,0)).predict(x).all()
    with pytest.raises(ValueError):
        Policy("weighted",weight=2).predict(x)


def test_threshold_brute_force():
    rng = np.random.default_rng(2)
    y = np.arange(100)%2
    for cap in (0,.01,.05,.1,.2,1):
        for _ in range(10):
            s = rng.integers(10,size=len(y))
            expected = max((int(y[s>=c].sum()),-int((1-y[s>=c]).sum()))
                           for c in range(11) if (1-y[s>=c]).sum() <= cap*50)
            tp,neg,c = optimal(y,s,cap)
            assert expected == (tp,neg) == (y[s>=c].sum(),-(1-y[s>=c]).sum())


def test_disjoint_and_heldout_labels_unused():
    y = np.arange(100)%2
    x = np.random.default_rng(42).random((100,2))
    groups = np.arange(100)//10
    seen = np.zeros(100)
    for _,fit,t,ev in partitions(y,groups):
        seen += ev
        assert not set(groups[ev]) & set(groups[fit|t])
        assert not set(groups[fit]) & set(groups[t])
        if seen.sum() == ev.sum():
            assert tune(x,y,fit,t) == tune(x,y^ev,fit,t)
    assert np.all(seen==1)


def test_bootstrap_ties():
    y = np.array([1,0,1,0])
    s = np.array([.3,.3,.2,.1])
    g = np.array([0,0,1,1])
    weights = np.tile([[1,1],[2,0],[0,2]],(20,1))
    assert np.allclose(bootstrap_ap(y,s,g,weights),
                       [average_precision_score(y,s,sample_weight=w[g]) for w in weights])
