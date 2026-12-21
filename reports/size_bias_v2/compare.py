import json

import numpy as np

from .audit import arrays, best, evaluate, metric
from .prepare import OUT, read, sha, write


def main():
    names=['mean','attention','normalized','stratified','hard']
    def load(p):return json.loads((OUT/p).read_bytes())
    plan=load('cohorts.json')
    train=arrays(read('train.csv'))
    valid=arrays(read('valid.csv'))
    x={k:v[plan['valid']] for k,v in valid.items()}
    y=x['label']
    assert len(y)==4096 and sum(y)==125 and not set(train['project'])&set(x['project'])
    assert set(plan['candidates']).isdisjoint(plan['natural'])
    groups,ix=np.unique(x['project'],return_inverse=True)
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000)
    denom=weights@np.bincount(ix,weights=y)
    candidates=read('mining.csv')
    mined=[]
    assert sorted(int(r['index']) for r in candidates)==plan['candidates']
    for b,q in enumerate(plan['quota']):
        choices=[r for r in candidates if int(r['group'])==b]
        assert len(choices)==2*q
        choices.sort(key=lambda r:(-float(r['score']),int(r['index'])))
        for j,row in enumerate(choices):
            i=int(row['index'])
            assert train['label'][i]==0 and int(row['id'])==train['id'][i] and train['group'][i]==b
            assert int(row['selected'])==int(j<q)
            if j < q:
                mined.append(i)
    scores={}
    summary=[]
    examples=[]
    decisions={}
    for name in names:
        a=load(name+'.json')
        assert a['updates']==64 and a['predictions']==sha(OUT/(name+'.csv')) and a['cohorts']==sha(OUT/'cohorts.json')
        idx = (
            plan["natural"]
            if name in names[:3]
            else (plan["stratified"] if name == "stratified" else sorted(mined + plan["positive"]))
        )
        if name == "mean":
            ref = a
        assert a['initial']==ref['initial']
        if name in names[:3]:
            assert a["batch_order"] == ref["batch_order"]
        assert train['id'][idx].tolist()==a['ids'] and len(set(idx))==2048
        assert [i for i in idx if train['label'][i]]==plan['positive']
        g=train['group'][idx]
        labels=train['label'][idx]
        for j in range(6):
            examples.append(dict(arm=name,group=j,positive=int(sum((labels==1)&(g==j))),negative=int(sum((labels==0)&(g==j)))))
        pred={int(r['id']):r for r in read(name+'.csv')}
        assert len(pred)==len(y) and all(int(pred[i]['label'])==y[j] for j,i in enumerate(x['id']))
        s=np.array([float(pred[i]['score']) for i in x['id']])
        scores[name]=s
        d=s>=best(y,s)
        decisions[name]=d.astype(int)
        m=metric(y,s,d)
        assert np.isclose(m['recall'],a['recall']) and np.isclose(m['ap'],a['ap'])
        sub={}
        for group, mask in [
            ("small", x["nodes"] <= 128),
            ("medium", (x["nodes"] > 128) & (x["nodes"] <= 512)),
            ("large", x["nodes"] > 512),
        ]:
            z=metric(y[mask],s[mask],d[mask])
            for key in ("positive", "tp", "recall", "fp", "fpr"):
                sub[group + "_" + key] = z[key]
        for baseline in ['mean','stratified'] if name=='hard' else ['mean']:
            delta=weights@np.bincount(ix,weights=(decisions[name]-decisions[baseline])*y)
            lo,hi=np.percentile(delta[denom>0]/denom[denom>0],[2.5,97.5])
            sub[baseline+'_low']=lo
            sub[baseline+'_high']=hi
        summary.append(
            dict(
                arm=name,
                **m,
                **sub,
                **{
                    k: a[k]
                    for k in [
                        "train_seconds",
                        "validation_seconds",
                        "peak_mib",
                        "mining_seconds",
                        "validation_bce",
                        "clipped",
                        "threshold",
                        "updates",
                        "total_seconds",
                    ]
                },
            )
        )
    for a in summary:
        a.setdefault('stratified_low','')
        a.setdefault('stratified_high','')
    evaluate(x,scores,'pilot_')
    write('pilot_summary.csv',summary)
    write('sampling.csv',examples)
    print(len(groups),'validation projects, all controls verified')
    for a in summary:
        print(a["arm"], a["tp"], a["fp"], a["ap"], a["small_tp"], a["medium_tp"], a["large_tp"])


if __name__ == "__main__":
    main()
