"""Run from repository root with python -m backend.ml.evaluation.validation_ensemble."""
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from .ensemble import Policy, align, candidates, optimal

OUT = Path("reports/ensemble_validation")
CAPS = (1, 5, 10, 20)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load():
    root = Path("artifacts/checkpoints/rtx4050")
    base = root / "hybrid-rgcn/seed42/bf16"
    files = dict(hybrid_checkpoint=base/"best_codebert.pt",
                 gatv2_checkpoint=root/"gatv2/seed42/bf16/best_codebert.pt",
                 manifest=Path("artifacts/manifests/primevul_project_disjoint/development/valid.jsonl"),
                 gat=Path("reports/GATv2_validation_epoch2/logits.csv"),
                 hybrid=base/"validation_epoch_01.csv",
                 source=Path("data/primevul/project_split/primevul_valid.jsonl"))
    ref = json.loads(Path("reports/Hybrid_RGCN_vs_GATv2/metadata.json").read_bytes())
    hashes = {k: digest(p) for k,p in files.items()}
    for k in ("manifest", "hybrid_checkpoint", "gatv2_checkpoint"):
        if hashes[k] != ref[k+"_sha256"]:
            raise ValueError(k)
    if hashes["gat"] != json.loads(files["gat"].with_name("validation.json").read_bytes())["logits_sha256"]:
        raise ValueError("GAT prediction fingerprint")
    ids,y,x = align(read(files["gat"]), read(files["hybrid"]))
    manifest = [json.loads(line) for line in files["manifest"].read_bytes().splitlines()]
    projects = {}
    with files["source"].open(encoding="utf8") as f:
        for i,line in enumerate(f,1):
            r = json.loads(line)
            projects[i] = str(r["idx"]), int(r["target"]), r["project"].strip().casefold()
    groups = []
    for fid,label,r in zip(ids,y,manifest,strict=True):
        key,target,g = projects[r["source_line"]]
        if not g or key != fid or target != label or str(r["function_id"]) != fid or r["split"] != "valid":
            raise ValueError("source mismatch")
        groups.append(g)
    return np.array(ids),y,x,np.array(groups),hashes


def partitions(y,g):
    fold = np.zeros(len(y),int)
    for i,(_,test) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(y,y,g)):
        fold[test] = i
    for i in range(5):
        delta = (fold-i)%5
        masks = (delta>=3, (delta==1)|(delta==2), delta==0)
        if sum(len(set(g[m])) for m in masks) != len(set(g)):
            raise ValueError("project leakage")
        yield i+1, *masks


def tune(x,y,fit,tune_mask):
    best = {}
    for policy in candidates(x[fit],y[fit]):
        s = policy.score(x[tune_mask])
        for cap in CAPS:
            tp,neg,cut = optimal(y[tune_mask],s,cap/100)
            key = policy.method,cap
            if key not in best or (tp,neg)>best[key][:2]:
                best[key] = tp,neg,replace(policy,threshold=cut)
    return best


def metrics(y,d,w):
    tp,fp,fn,tn = [w @ mask.astype(float) for mask in
                    (d & (y==1), d & (y==0), ~d & (y==1), ~d & (y==0))]
    return dict(recall=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/np.maximum(1,tp+fp),
                f2=5*tp/(5*tp+4*fn+fp),tp=tp,fp=fp,fn=fn,tn=tn)


def bootstrap_ap(y,s,g,weights):
    order = np.argsort(-s)
    ends = np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
    results = []
    for batch in np.array_split(weights,40):
        mass = batch[:,g[order]]
        tp = np.cumsum(mass*y[order],axis=1)[:,ends]
        total = np.cumsum(mass,axis=1)[:,ends]
        results.extend((np.diff(tp,prepend=0,axis=1)*tp/np.maximum(total,1)).sum(1)/tp[:,-1])
    return np.array(results)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ids,y,x,g,hashes = load()
    (OUT/"sha256.json").write_text(json.dumps(hashes,indent=2))
    folds = np.zeros(len(y),int)
    scores,flags,settings,models = {},{},{},{}
    details = []
    for i,fit,t,ev in partitions(y,g):
        folds[ev] = i
        best = tune(x,y,fit,t)
        settings[i] = []
        for (name,cap),(tp,neg,p) in best.items():
            models[name] = p
            settings[i].append(dict(cap=cap,**asdict(p)))
            p = Policy(**json.loads(json.dumps(asdict(p))))
            decision = p.predict(x[t])
            if (sum(y[t][decision]),sum(1-y[t][decision])) != (tp,-neg) or -neg*100>cap*sum(1-y[t]):
                raise ValueError("cutoff verification failed")
            s,d = p.score(x[ev]),p.predict(x[ev])
            scores.setdefault((name,cap),np.zeros(len(y)))[ev] = s
            flags.setdefault((name,cap),np.zeros(len(y),bool))[ev] = d
            details.append(dict(fold=i,method=name,cap=cap,n=sum(ev),positives=sum(y[ev]),
                                tuning_tp=tp,tuning_fp=-neg,ap=average_precision_score(y[ev],s),
                                **metrics(y[ev],d,np.ones(sum(ev)))))
    save("folds",details)
    (OUT/"policies.json").write_text(json.dumps(settings,indent=2))
    save("decisions",[dict(function_id=fid,project=g[j],fold=folds[j],label=y[j],
                           **{f"{m}_{c}":int(d[j]) for (m,c),d in flags.items()})
                      for j,fid in enumerate(ids)])
    _,group = np.unique(g,return_inverse=True)
    n = max(group)+1
    weights = np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=1000)
    w = weights[:,group].astype(float)
    results,unique = [],[]
    for (name,cap),d in flags.items():
        s = scores[name,cap]
        point = metrics(y,d,np.ones(len(y)))
        point["ap"] = average_precision_score(y,s)
        ci = metrics(y,d,w)
        ci["ap"] = bootstrap_ap(y,s,group,weights)
        delta = d.astype(int)-flags["hybrid",cap]
        ci["gain_vs_hybrid"] = (w@(delta*y))/(w@y)
        row = dict(method=name,cap=cap,**point)
        for k,v in ci.items():
            row[k+"_low"],row[k+"_high"] = np.percentile(v,[2.5,97.5])
        for tag,base in [("gat",flags["gat",cap]),("hybrid",flags["hybrid",cap]),
                         ("either",flags["gat",cap]|flags["hybrid",cap])]:
            mask = d & ~base & (y==1)
            row["extra_vs_"+tag] = sum(mask)
            unique.extend(dict(method=name,cap=cap,relative_to=tag,function_id=i) for i in ids[mask])
        results.append(row)
    save("summary",results)
    save("unique",unique)
    timings = []
    for name,p in models.items():
        for size in (1,1024):
            sample = x[:size]
            for _ in range(50):
                p.predict(sample)
            elapsed = []
            for _ in range(1000):
                start = perf_counter_ns()
                p.predict(sample)
                elapsed.append((perf_counter_ns()-start)/1000)
            timings.append(dict(method=name,batch=size,median_us=np.median(elapsed),
                                p95_us=np.percentile(elapsed,95)))
    save("latency",timings)


if __name__ == "__main__":
    main()
