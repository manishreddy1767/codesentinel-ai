"""Run from repo root with python -m reports.hybrid_v2_results.generate."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

out=Path(__file__).parent
run=Path('artifacts/checkpoints/primevul_v2/hybrid-rgcn/seed42-g2-w100')
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(name,data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

history=load(run/'training_history.json')
epochs=history['history']
best=max(epochs,key=lambda r:(r['monitor_score'],r['valid_pr_auc']))
assert best['epoch']==history['best_epoch']==2 and len(epochs)==5
cov=load(Path('artifacts/cpg/primevul_project_disjoint/valid/coverage.json'))
raw=cov['vulnerable']['total']
assert cov['split']=='valid' and raw==717
meta=rows(Path('reports/size_bias_v2/valid.csv'))
ids=[int(r['id']) for r in meta]
y=np.array([int(r['label']) for r in meta])
project=np.array([r['project'] for r in meta])
nodes=np.array([int(r['nodes']) for r in meta])
common=np.array([r['status']!='recovered' for r in meta])
allrows=np.ones(len(y),bool)
assert len(set(ids))==len(ids)==15567 and y.sum()==474 and common.sum()==14876 and y[common].sum()==445
info=load(Path('reports/primevul_v2/hybrid-rgcn.json'))
manifest=Path('artifacts/primevul_v2/manifests/valid.jsonl')
assert sha(manifest)==info['manifest']
with manifest.open('rb') as f:
    for a,b in zip(meta,map(json.loads,f),strict=True):
        assert (int(a["id"]), int(a["label"]), a["project"], a["status"], "valid") == tuple(
            b[k] for k in ("function_id", "label", "project", "status", "split")
        )


def scores(p,old=False):
    data=rows(p)
    d={int(r['function_id']):r for r in data}
    assert len(d)==len(data) and set(d)==set(np.array(ids)[common if old else allrows])
    assert all(d[i]['split']=='valid' and int(d[i]['label'])==label for i,label in zip(ids,y, strict=False) if i in d)
    s=np.array([float(d[i]['hybrid_probability' if old else 'probability']) if i in d else np.nan for i in ids])
    assert ((s[np.isfinite(s)]>=0)&(s[np.isfinite(s)]<=1)).all() and np.isfinite(s).sum()==len(d)
    return s
v1=scores(Path('reports/Hybrid_RGCN_vs_GATv2/paired_predictions.csv'),True)
prior=Path('reports/primevul_v2/hybrid-rgcn.csv')
assert sha(prior)==info['predictions']
bridge=scores(prior)
def ratio(a,b):return a/b if b else None
def measure(s,mask,cap=5,cut=None):
    a,b=y[mask],s[mask]
    if cut is None:
        f,r,c=roc_curve(a,b,drop_intermediate=False)
        cut=c[np.argmax(np.where(f<=cap/100,r,-1))]
    tn,fp,fn,tp=map(int,np.bincount(2*a+(b>=cut),minlength=4))
    return dict(n=len(a),positive=tp+fn,cut=float(cut),tn=tn,fp=fp,fn=fn,tp=tp,
                recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn),precision=ratio(tp,tp+fp),
                f2=ratio(5*tp,5*tp+4*fn+fp),ap=average_precision_score(a,b) if tp+fn else None,
                auc=roc_auc_score(a,b) if len(set(a))==2 else None)
e=[]
for h in epochs:
    s=scores(run/f"validation_epoch_{h['epoch']:02}.csv")
    if h is best:
        v2 = s
    m=measure(s,allrows)
    assert np.isclose(m['ap'],h['valid_pr_auc']) and np.isclose(m['recall'],h['monitor_score'])
    g=h['gradient_diagnostics']['pre_clip_norm']
    assert np.isfinite(list(g.values())).all()
    e.append(
        dict(
            epoch=h["epoch"],
            **m,
            source_recall=m["tp"] / raw,
            **{k: v for k, v in h.items() if k not in ["epoch", "gradient_diagnostics"]},
            **g,
        )
    )
save('epochs.csv',e)
models = [
    ("v1 original", v1, common),
    ("v1 on v2 matched", bridge, common),
    ("v2 matched", v2, common),
    ("v1 on v2 expanded", bridge, allrows),
    ("v2 expanded", v2, allrows),
]
comparisons=[]
for name,s,mask in models:
    for cap in (1,5,10,20):
        m=measure(s,mask,cap)
        assert 100*m['fp']<=cap*(m['tn']+m['fp'])
        comparisons.append(dict(model=name,cap=cap,**m,source_recall=m['tp']/raw))
save('comparison.csv',comparisons)
cut=measure(v2,allrows)['cut']
original=v1>=measure(v1,common)['cut']
new=v2>=measure(v2,common)['cut']
def count(m):return int((common&(y==1)&m).sum())
print('shared, gained, lost',count(new&original),count(new&~original),count(~new&original))
for name, groups in [
    (
        "sizes",
        zip(
            ["1–32", "33–128", "129–256", "257–512", "513–1024", ">1024"],
            [np.searchsorted([32, 128, 256, 512, 1024], nodes) == i for i in range(6)],
            strict=False,
        ),
    ),
    ("projects", [(p, project == p) for p in sorted(set(project))]),
    ("coverage", [("matched", common), ("recovered", ~common)]),
]:
    data=[dict(group=k,**measure(v2,b,cut=cut)) for k,b in groups]
    for field in ('n','tp','fn','fp','tn'):
        assert sum(r[field] for r in data)==measure(v2,allrows,cut=cut)[field]
    save(name+'.csv',sorted(data,key=lambda r:-r['positive']) if name=='projects' else data)
log=(run/'training.log').read_text(encoding='utf8').splitlines()
start,end=[datetime.strptime(s[:24],'%a %b %d %H:%M:%S %Y') for s in (log[0],log[-1])]
print(
    "elapsed",
    end - start,
    "train seconds",
    sum(r["train_seconds"] for r in e),
    "tuned",
    measure(v2, allrows, cut=history["best_threshold"]),
)
print('v2 sha',sha(run/'best_codebert.pt'))
print('gpu max',np.loadtxt(run/'gpu.csv',delimiter=',',usecols=(2,3)).max(axis=0))
