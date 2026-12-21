"""Nested validation for frozen Hybrid and two-score stacking."""
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from .ensemble import Policy, candidates
from .validation_ensemble import CAPS, load

OUT = Path("reports/nested_thresholds")
SEED = 42


def split(y, groups, k):
    folds = np.full(len(y), -1)
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
    for i, (train, hold) in enumerate(cv.split(y, y, groups)):
        if set(groups[train]) & set(groups[hold]):
            raise ValueError("overlapping projects")
        folds[hold] = i
    if np.any(folds < 0):
        raise ValueError("incomplete folds")
    return folds


def cutoff(y, scores, folds, cap):
    """Maximize TP subject to each supplied group's FP budget, then minimize FP."""
    if not 0 <= cap <= 100 or not np.isfinite(scores).all():
        raise ValueError("invalid cap or score")
    lower = -np.inf
    for k in np.unique(folds):
        negatives = np.sort(scores[(folds == k) & (y == 0)])[::-1]
        allowed = len(negatives) * cap // 100
        if allowed < len(negatives):
            lower = max(lower, negatives[allowed])
    accepted = scores[(y == 1) & (scores > lower)]
    return float(accepted.min()) if len(accepted) else 2.0


def stack(x, y):
    return next(p for p in candidates(x, y) if p.method == "stack")


def select(x, y, groups):
    inner = split(y, groups, 4)
    oof = np.empty(len(y))
    for k in range(4):
        hold = inner == k
        oof[hold] = stack(x[~hold], y[~hold]).score(x[hold])
    policies = {}
    for model, scores in [(Policy("hybrid"), x[:, 1]), (stack(x, y), oof)]:
        for rule, bins in [("pooled", np.zeros_like(inner)), ("robust", inner)]:
            for cap in CAPS:
                threshold = cutoff(y, scores, bins, cap)
                for b in np.unique(bins):
                    neg = (bins == b) & (y == 0)
                    if 100 * sum(scores[neg] >= threshold) > cap * sum(neg):
                        raise ValueError("threshold exceeds inner budget")
                policies[rule, cap, model.method] = replace(model, threshold=threshold)
    return policies, inner


def rates(counts):
    tp, fp, fn, tn = counts.T
    with np.errstate(invalid="ignore"):
        return dict(recall=tp/(tp+fn), precision=tp/np.maximum(1,tp+fp),
                    f2=5*tp/(5*tp+4*fn+fp), fpr=fp/(fp+tn))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ids, y, x, g, hashes = load()
    if hashes != json.loads(Path("reports/ensemble_validation/sha256.json").read_text()):
        raise ValueError("input fingerprint mismatch")
    OUT.mkdir(exist_ok=True, parents=True)
    outer = split(y, g, 5)
    projects, index = np.unique(g, return_inverse=True)
    n = len(projects)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000)
    decisions, records = {}, []
    for k in range(6):
        dev = outer != k
        policies, inner = select(x[dev], y[dev], g[dev])
        records.append(dict(scope=k+1 if k<5 else "final",
                            inner_projects=[sorted(set(g[dev][inner==j])) for j in range(4)],
                            held_out=sorted(set(g[~dev])), policies=[
                                dict(rule=r, cap=c, **asdict(p)) for (r,c,m),p in policies.items()]))
        if k == 5:
            continue
        for key,p in policies.items():
            loaded = Policy(**json.loads(json.dumps(asdict(p))))
            decisions.setdefault(key, np.zeros(len(y),bool))[~dev] = loaded.predict(x[~dev])
    config = dict(seed=SEED, numpy=np.__version__, sklearn=sklearn.__version__, sha256=hashes,
                  columns=["gatv2_probability","hybrid_probability"], comparison=">=", runs=records)
    (OUT/"policies.json").write_text(json.dumps(config,indent=2))
    save("decisions", [dict(function_id=fid,project=g[i],fold=outer[i]+1,label=y[i],
                            **{f"{r}_{c}_{m}":int(d[i]) for (r,c,m),d in decisions.items()})
                       for i,fid in enumerate(ids)])
    summary, details, paired = [], [], {}
    for (r,c,m),d in decisions.items():
        counts = np.array([np.bincount(index[mask],minlength=n) for mask in
                           (d & (y==1),d & (y==0),~d & (y==1),~d & (y==0))]).T
        base = dict(rule=r,cap=c,model=m)
        for project,ct in zip(projects,counts, strict=False):
            details.append(dict(**base,project=project,fold=outer[g==project][0]+1,
                                **dict(zip(("tp","fp","fn","tn"),ct, strict=False)),**rates(ct)))
        fpr = rates(counts)["fpr"]
        row = dict(**base,**rates(counts.sum(0)),over=sum(fpr>c/100),
                   eligible=sum(np.isfinite(fpr)),median=np.nanmedian(fpr),worst=np.nanmax(fpr))
        draws = rates(weights @ counts)
        paired[r,c,m] = draws
        for name,values in draws.items():
            row[name+"_lo"],row[name+"_hi"] = np.nanpercentile(values,[2.5,97.5])
        summary.append(row)
    save("projects",details)
    save("summary",summary)
    differences = []
    for (r,c,m),draws in paired.items():
        if m == "hybrid":
            for metric,v in draws.items():
                lo,hi = np.nanpercentile(v-paired[r,c,"stack"][metric],[2.5,97.5])
                differences.append(dict(rule=r,cap=c,metric=metric,lo=lo,hi=hi))
    save("hybrid_minus_stack",differences)


if __name__ == "__main__":
    main()
