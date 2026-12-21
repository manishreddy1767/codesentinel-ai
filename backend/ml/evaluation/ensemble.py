"""Validation-only alignment and reusable two-score policies. GATv2 is column zero."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def align(left, right):
    def index(rows):
        result = {}
        for row in rows:
            key = str(row["function_id"]).strip()
            if not key or key == "None" or key in result or row["split"] != "valid":
                raise ValueError("invalid ID, duplicate ID or non-validation split")
            if str(row["label"]) not in ("0", "1"):
                raise ValueError("non-binary label")
            result[key] = (int(row["label"]), float(row["probability"]))
        return result

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys() or any(a[i][0] != b[i][0] for i in a):
        raise ValueError("unmatched functions or labels")
    return list(a), np.array([v[0] for v in a.values()]), checked(
        [[a[i][1], b[i][1]] for i in a])


def checked(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("expected two finite probabilities per function")
    return x


@dataclass(frozen=True)
class Policy:
    method: str
    threshold: float = 0.5
    weight: float = 0.5
    ratio: float = 1.0
    coefficients: tuple = ()

    def score(self, x):
        a, b = checked(x).T
        if not (0 <= self.weight <= 1 and 0 < self.ratio < np.inf
                and np.isfinite(self.threshold)):
            raise ValueError("invalid policy parameters")
        if self.method == "gat":
            return a
        if self.method == "hybrid":
            return b
        if self.method == "max":
            return np.maximum(a, b)
        if self.method in ("or", "and"):
            combine = np.maximum if self.method == "or" else np.minimum
            return combine(a / self.ratio, b)
        if self.method == "weighted":
            return self.weight * a + (1 - self.weight) * b
        if self.method == "stack":
            u, v, bias = self.coefficients
            if not np.isfinite([u, v, bias]).all():
                raise ValueError("invalid stack")
            return expit(u * a + v * b + bias)
        raise ValueError(self.method)

    def predict(self, x):
        return self.score(x) >= self.threshold


_WEIGHTS = np.linspace(0, 1, 21)
_RATIOS = np.geomspace(.25, 4, 41)


def candidates(x, y, weights=_WEIGHTS, ratios=_RATIOS):
    stack = LogisticRegression(C=1, max_iter=1000).fit(checked(x), y)
    for name in ("gat", "hybrid", "max"):
        yield Policy(name)
    yield Policy("stack", coefficients=(*stack.coef_[0], stack.intercept_[0]))
    for w in weights:
        yield Policy("weighted", weight=float(w))
    for r in ratios:
        for name in ("or", "and"):
            yield Policy(name, ratio=float(r))


def optimal(y, scores, cap):
    """Return (TP, negative FP, threshold) with an inclusive, tie-safe cutoff."""
    y, scores = np.asarray(y), np.asarray(scores, float)
    if (not 0 <= cap <= 1 or y.ndim != 1 or y.shape != scores.shape
            or set(y.tolist()) != {0, 1} or not np.isfinite(scores).all()):
        raise ValueError("invalid threshold search inputs")
    order = np.argsort(-scores)
    s = scores[order]
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    tp = y[order].cumsum()[end]
    fp = end + 1 - tp
    n = np.searchsorted(fp, int(cap * (len(y) - tp[-1])), side="right")
    if not n or not tp[n-1]:
        return 0, 0, float(np.nextafter(s[0], np.inf))
    i = np.searchsorted(tp, tp[n-1])
    return int(tp[i]), -int(fp[i]), float(s[end[i]])
