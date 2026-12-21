"""Size diagnostics, project-transfer thresholds and exact matched comparisons."""
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prepare import DEV, OUT, SEED, read, sha, write


def arrays(rows):
    return {k:np.array([r[k] if k in ('project','status') else int(r[k]) for r in rows]) for k in rows[0]}

def best(y,s):
    f,t,c=roc_curve(y,s,drop_intermediate=False)
    return c[np.argmax(np.where(f<=.05,t,-1))]

def metric(y,s,d):
    tn,fp,fn,tp=map(int,np.bincount(y*2+d,minlength=4))
    return dict(n=len(y),positive=int(sum(y)),tn=tn,fp=fp,fn=fn,tp=tp,recall=tp/(tp+fn),fpr=fp/(fp+tn),
                precision=tp/max(1,tp+fp),f2=5*tp/(5*tp+4*fn+fp),ap=float(average_precision_score(y,s)),
                auc=float(roc_auc_score(y,s)))

def folds(y,g):
    k=np.zeros(len(g),int)
    for j,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(y,y,g),1):
        assert not set(g[a])&set(g[b])
        k[b]=j
    assert k.min()>0
    return k

def transfer(y,s,k):
    d=np.zeros(len(y),bool)
    details=[]
    for i in range(1,6):
        m=k==i
        cut=best(y[~m],s[~m])
        d[m]=s[m]>=cut
        details.append(dict(fold=i,cut=float(cut),**metric(y[m],s[m],d[m])))
    return d,details

def match(x,keys):
    groups=defaultdict(lambda:[[],[]])
    for i, y in enumerate(x["label"]):
        groups[tuple(x[key][i] for key in keys)][y].append(i)
    rng=np.random.default_rng(SEED)
    pairs=[]
    for neg,pos in groups.values():
        rng.shuffle(neg)
        rng.shuffle(pos)
        pairs.extend(zip(pos,neg, strict=False))
    a,b=np.array(pairs).T
    for key in keys:
        assert np.array_equal(x[key][a], x[key][b])
    assert len(set(a)|set(b))==2*len(a)
    return a,b

def evaluate(x,scores,prefix=''):
    y=x['label']
    k=folds(y,x['project'])
    stats,byfold,bygroup,corr,matched=[],[],[],[],[]
    for name,s in scores.items():
        assert np.isfinite(s).all()
        threshold=best(y,s)
        d=s>=threshold
        held,details=transfer(y,s,k)
        stats.append(dict(model=name,policy='pooled',cut=threshold,**metric(y,s,d)))
        stats.append(dict(model=name,policy='transfer',cut='',**metric(y,s,held)))
        byfold.extend(dict(model=name,**r) for r in details)
        for group in range(6):
            m=x['group']==group
            if m.any() and len(set(y[m]))==2:
                bygroup.append(dict(model=name,group=group,**metric(y[m],s[m],d[m])))
        for key in ['nodes','kept','lines','bytes','edges','chunks']:
            if key not in x:
                continue
            for condition,mask in [('all',y>=0),('negative',y==0),('positive',y==1)]:
                corr.append(dict(model=name,size=key,subset=condition,
                                 spearman=spearmanr(s[mask],x[key][mask]).statistic,
                                 pearson_log_size=pearsonr(s[mask],np.log1p(x[key][mask])).statistic))
        for keys in [('nodes',),('project','nodes'),('project','lines'),('project','nodes','lines')]:
            a,b=match(x,keys)
            if not prefix and name=='hybrid':
                write(
                    "_".join(keys) + "_pairs.csv",
                    [dict(positive=x["id"][i], negative=x["id"][j]) for i, j in zip(a, b, strict=False)],
                )
            concordance=(s[a]>s[b]).astype(float)+.5*(s[a]==s[b])
            ids=np.r_[a,b]
            matched.append(dict(model=name,matching='+'.join(keys),pairs=len(a),
                                pair_win=concordance.mean(),**metric(y[ids],s[ids],d[ids])))
    for tag,a in [('performance',stats),('folds',byfold),('groups',bygroup),('correlation',corr),('matched',matched)]:
        write(prefix+tag+'.csv',a)
    return k

def main():
    x=arrays(read('valid.csv'))
    tr=arrays(read('train.csv'))
    assert not set(x['project'])&set(tr['project'])
    guided=DEV/'graphcodebert/primevul_valid_chunked.jsonl'
    chunks=[]
    with guided.open('rb') as f:
        for i,r in enumerate(map(json.loads,f)):
            assert r['function_id']==x['id'][i] and r['split']=='valid'
            chunks.append(len(r['chunks']))
    x['chunks']=np.array(chunks)
    folder=OUT.parent/'primevul_v2'
    assert sha(folder/'hybrid-rgcn.csv')==json.loads((folder/'hybrid-rgcn.json').read_bytes())['predictions']
    with (folder/'hybrid-rgcn.csv').open() as f:
        p={int(r['function_id']):(int(r['label']),float(r['probability'])) for r in csv.DictReader(f)}
    assert len(p)==len(x['id']) and all(p[i][0]==y for i,y in zip(x['id'],x['label'], strict=False))
    def size(a):return np.log1p(np.column_stack([a[k] for k in ('nodes','edges','lines','bytes','kept')]))
    fit=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
    fit.fit(size(tr),tr['label'])
    scores=dict(hybrid=np.array([p[i][1] for i in x['id']]),size_logistic=fit.predict_proba(size(x))[:,1],
                **{k:x[k] for k in ['nodes','kept','edges','bytes','lines','chunks']})
    k=evaluate(x,scores)
    write(
        "baselines.csv",
        [dict(id=x["id"][i], fold=k[i], **{key: v[i] for key, v in scores.items()}) for i in range(len(k))],
    )
    per=[]
    for project in sorted(set(x['project'])):
        for label in [0,1]:
            m=(x['project']==project)&(x['label']==label)
            if sum(m) < 10:
                continue
            per.append(dict(project=project,label=label,n=int(sum(m)),rho=spearmanr(scores['hybrid'][m],x['nodes'][m]).statistic))
    write('project_correlations.csv',per)
if __name__ == "__main__":
    main()
