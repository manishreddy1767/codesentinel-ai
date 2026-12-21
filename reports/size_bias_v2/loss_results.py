"""Paired seed and project bootstrap with thresholds refit per draw."""
import json

import numpy as np

from .audit import arrays, best, folds, metric, transfer
from .prepare import OUT, read, sha, write


def resample(y,s,groups,weights):
    order=np.argsort(-s)
    end=np.r_[np.flatnonzero(np.diff(s[order])),len(y)-1]
    out=[]
    for m in range(0,len(weights),64):
        w=weights[m:m+64,groups[order]]
        tp=np.cumsum(w*y[order],axis=1)[:,end]
        n=np.cumsum(w,axis=1)[:,end]
        fp=n-tp
        recall=np.where(20*fp<=fp[:,[-1]],tp,0).max(1)/tp[:,-1]
        ap=(np.diff(tp,prepend=0,axis=1)*tp/np.maximum(1,n)).sum(1)/tp[:,-1]
        out.append(np.column_stack([recall,ap]))
    return np.concatenate(out)

def main():
    from .loss_grid import GRID, name
    plan=json.loads((OUT/'cohorts.json').read_bytes())
    v=arrays(read('valid.csv'))
    t=arrays(read('train.csv'))
    y=v['label'][plan['valid']]
    ids=v['id'][plan['valid']]
    projects=v['project'][plan['valid']]
    assert len(set(ids))==4096 and y.sum()==125
    assert not set(t['project'])&set(projects) and not set(t['id'])&set(ids)
    k=folds(y,projects)
    groups,ix=np.unique(projects,return_inverse=True)
    rng=np.random.default_rng(42)
    n=len(groups)
    weights=rng.multinomial(n,np.full(n,1/n),size=2500)
    weights=weights[(weights@np.bincount(ix,weights=y)>0)&(weights@np.bincount(ix,weights=1-y)>0)][:2000]
    assert len(weights)==2000
    seeds=rng.integers(0,3,(len(weights),3))
    rows=[]
    summary=[]
    for g,w in GRID:
        draws=[]
        arm=[]
        for seed in [42,43,44]:
            key=name(seed,g,w)
            a=json.loads((OUT/(key+'.json')).read_bytes())
            base=json.loads((OUT/(name(seed,0,1.)+'.json')).read_bytes())
            assert a['ids']==t['id'][plan['natural']].tolist()
            assert a['cohorts']==sha(OUT/'cohorts.json') and a['predictions']==sha(OUT/(key+'.csv'))
            assert all(base[j]==a[j] for j in ('initial','batch_order','ids'))
            assert (seed,g,w)==(a['seed'],a['gamma'],a['weight_scale'])
            raw=read(key+'.csv')
            pred={int(r['id']):r for r in raw}
            assert len(pred) == len(raw) == len(ids) and all(
                int(pred[i]["label"]) == label for i, label in zip(ids, y, strict=False)
            )
            s=np.array([float(pred[i]['score']) for i in ids])
            cut=best(y,s)
            stats=metric(y,s,s>=cut)
            assert stats['fpr']<=.05 and np.isclose(cut,a['threshold'])
            assert np.allclose([stats['recall'],stats['ap']],[a['recall'],a['ap']])
            h=metric(y,s,transfer(y,s,k)[0])
            diag=a['grad']
            assert diag['updates']==a['updates']==64 and np.isfinite(list(diag.values())).all()
            row = dict(
                seed=seed,
                gamma=g,
                scale=w,
                threshold=cut,
                **stats,
                transfer_recall=h["recall"],
                transfer_fpr=h["fpr"],
                **diag,
                **{j: a[j] for j in ("train_seconds", "validation_seconds", "peak_mib", "validation_bce")},
            )
            rows.append(row)
            arm.append(row)
            draws.append(resample(y,s,ix,weights))
        data=np.stack(draws,axis=1)[np.arange(len(weights))[:,None],seeds].mean(1)
        if not g:
            reference=data
            control=arm
        result=dict(gamma=g,scale=w)
        for j,key in enumerate(('recall','ap')):
            for prefix,samples in [('',data),('delta_',data-reference)]:
                col=prefix+key
                result[col]=np.mean([r[key]-(c[key] if prefix else 0) for r,c in zip(arm,control, strict=False)])
                result[col+'_lo'],result[col+'_hi']=np.percentile(samples[:,j],[2.5,97.5])
        for key in (
            "fpr",
            "transfer_recall",
            "transfer_fpr",
            "p50",
            "p95",
            "clipped",
            "train_seconds",
            "validation_seconds",
            "validation_bce",
        ):
            result[key]=np.mean([r[key] for r in arm])
        for key in ('max','peak_mib'):
            result[key]=max(r[key] for r in arm)
        summary.append(result)
    write('loss_runs.csv',rows)
    write('loss_summary.csv',summary)
    print('winner',max(summary,key=lambda r:(r['recall'],r['ap'])))
if __name__ == "__main__":
    main()
