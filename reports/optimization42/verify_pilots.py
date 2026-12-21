"""Audit bounded pilot logs without importing training launchers."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

root=Path('artifacts/pilots/optimization42')
out=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def readids(split):
    path=Path('artifacts/pilots/stability42/data')/(split+'.ids.jsonl')
    with path.open() as f:
        return [(r['function_id'],r['target']) for r in map(json.loads,f)]

def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def compare(names):
    train=readids('train')
    valid=dict(readids('valid'))
    info={int(r['function_id']):r for r in records(out/'functions.csv')}
    assert len(valid)==4096 and len(train)==2048 and not set(dict(train)) & set(valid)
    ids=sorted(valid)
    y=np.array([valid[i] for i in ids])
    project=np.array([info[i]['project'] for i in ids])
    big=np.array([int(info[i]['nodes'])>512 for i in ids])
    groups,idx=np.unique(project,return_inverse=True)
    folds={int(r['function_id']):int(r['fold']) for r in records(Path('reports/nested_thresholds/decisions.csv'))}
    fold=np.array([folds[i] for i in ids])
    n=len(groups)
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    denom=w@np.bincount(idx,weights=y,minlength=n)
    totals=[]
    predictions=[]
    batches_ref=None
    for name in names:
        folder=root/name
        result=json.loads((folder/'result.json').read_bytes())
        batches=json.loads((folder/'batches.json').read_bytes())
        draws=[i for b in batches for i in b]
        assert len(batches)==512 and all(len(b)==4 for b in batches)
        labels=[train[i][1] for i in draws]
        assert (sum(labels),len(set(draws)))==((1024,1080) if name=='balanced' else (56,2048))
        if name!='balanced':
            if batches_ref is None:
                batches_ref = batches
            assert batches==batches_ref
        else:
            assert all(sum(train[i][1] for i in b)==2 for b in batches)
        records_in=records(folder/'valid.csv')
        assert len(records_in)==len(ids)
        assert {int(r['function_id']):int(r['label']) for r in records_in}==valid
        scores={int(r['function_id']):float(r['score']) for r in records_in}
        s=np.array([scores[i] for i in ids])
        assert np.isfinite(s).all()
        f,t,_=roc_curve(y,s,drop_intermediate=False)
        a=result['summary']
        d=s>=a['threshold']
        assert (sum(d& (y==1)),sum(d & (y==0)))==(a['tp'],a['fp'])
        assert a['fp']<=198 and np.isclose(max(t[f<=.05]),a['valid_recall_5'])
        assert np.isclose(average_precision_score(y,s),a['pr_auc'])
        held=np.zeros(len(ids),bool)
        for k in np.unique(fold):
            mask=fold==k
            assert not set(project[mask]) & set(project[~mask])
            u,v,cuts=roc_curve(y[~mask],s[~mask],drop_intermediate=False)
            cutoff=cuts[np.argmax(np.where(u<=.05,v,-1))]
            held[mask]=s[mask]>=cutoff
        a.update(heldout_recall=float(held[y==1].mean()),heldout_fpr=float(held[y==0].mean()))
        train_stats=result['train']
        assert a['updates']==64 and not any(train_stats[k] for k in ('oom_retries','amp_skips','skipped_batches'))
        if name == "weighted":
            baseline = d
        gain=w@np.bincount(idx,weights=(d.astype(int)-baseline)*y,minlength=n)
        lo,hi=np.percentile(gain[denom>0]/denom[denom>0],[2.5,97.5])
        grad=train_stats['gradient_diagnostics']['by_class']
        a.update(precision=a['tp']/(a['tp']+a['fp']),fpr=a['fp']/3973,
                 f2=5*a['tp']/(4*123+a['tp']+a['fp']),
                 positive_draws=sum(labels),unique_draws=len(set(draws)),
                 mean_abs_grad_pos=grad['positive']['mean_abs_logit_gradient'],
                 mean_abs_grad_neg=grad['negative']['mean_abs_logit_gradient'],
                 recall_gain_low=lo,recall_gain_high=hi,
                 tp_small=int(sum(d & (y==1)&~big)),tp_large=int(sum(d & (y==1)&big)),
                 fp_large=int(sum(d & (y==0)&big)),fp_small=int(sum(d & (y==0)&~big)),
                 batches_sha256=digest(folder/'batches.json'),predictions_sha256=digest(folder/'valid.csv'))
        totals.append(a)
        predictions.extend(dict(method=name,function_id=i,label=valid[i],score=scores[i]) for i in ids)
        print(name,a['tp'],a['fp'],a['pr_auc'],lo,hi,a['tp_small'],a['tp_large'],a['fp_large'])
    write('pilots.csv',totals)
    write('pilot_scores.csv',predictions)
    prev=root.parent/'hybrid42/full_lr10'
    a={int(r['function_id']):float(r['score']) for r in records(prev/'valid.csv')}
    z=np.array([a[i] for i in ids])
    old=json.loads((prev/'result.json').read_bytes())['summary']
    print('prior weighted replay',old['tp'],old['fp'],old['pr_auc'],sum((z>=old['threshold'])!=baseline))
    assert old['valid_recall_5']==totals[0]['valid_recall_5']
    print('projects',len(groups),'large positives',sum(y[big]))

if __name__=='__main__':
    compare(('weighted','focal','balanced','hard'))
