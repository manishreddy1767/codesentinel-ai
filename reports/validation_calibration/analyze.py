import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

out=Path(__file__).resolve().parent
def save(name,header,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

rows=list(csv.DictReader(open(out.parent/'Hybrid_RGCN_vs_GATv2/paired_predictions.csv')))
src={}
for i,line in enumerate(open('data/primevul/project_split/primevul_valid.jsonl',encoding='utf8'),1):
    r=json.loads(line)
    src[i]=str(r['idx']),int(r['target']),r['project'].strip().casefold()
ids=[r['function_id'] for r in rows]
y=np.array([int(r['label']) for r in rows])
assert len(set(ids))==len(rows)==14876 and sum(y)==445
projects=[]
for r in rows:
    fid,label,project=src[int(r['source_line'])]
    assert (fid,label,'valid')==(r['function_id'],int(r['label']),r['split']) and project
    projects.append(project)
g=np.array(projects)
def col(k): return np.array([float(r[k]) for r in rows])
a,b=[col(m+'_logit') for m in ('gatv2','hybrid')]
p,q=[col(m+'_probability') for m in ('gatv2','hybrid')]
for x, s in [(a, p), (b, q)]:
    assert np.allclose(expit(x), s, atol=1e-7)
print('projects',len(set(g)))
for mask in [y>=0,y==1,y==0]:
    print(
        "correlations",
        *[
            round(v, 5)
            for v in (
                np.corrcoef(a[mask], b[mask])[0, 1],
                np.corrcoef(p[mask], q[mask])[0, 1],
                spearmanr(a[mask], b[mask]).statistic,
            )
        ],
    )
overlap=[]
for cap in (1,5,10,20):
    u,v=[col(f'{m}_{cap}pct')==1 for m in ('GATv2','Hybrid R-GCN')]
    counts=[int(sum(mask & (y==label))) for label in (1,0) for mask in (u&v,u&~v,v&~u,~u&~v)]
    overlap.append([cap,*counts,sum(counts[:3])/sum(y),sum(counts[4:7])/sum(1-y)])
    print(overlap[-1])
save(
    "overlap",
    "cap shared_tp gat_tp_only hybrid_tp_only missed shared_fp gat_fp_only hybrid_fp_only both_tn "
    "oracle_recall union_fpr",
    overlap,
)
fold=np.zeros(len(y),int)
for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(a,y,g),1):
    assert not set(g[tr])&set(g[te]) and len(set(y[te]))==2
    fold[te]=k
    print(k,len(te),sum(y[te]))
assert fold.min()>0
pred={}
stats=[]
for model,x,raw in [('gat',a,p),('hybrid',b,q)]:
    scores=dict(raw=raw,**{m:np.full(len(x),np.nan) for m in ['temperature','platt','isotonic']})
    for k in range(1,6):
        t=fold==k
        X,Y=x[~t],y[~t]
        for m,n in [('temperature',1),('platt',2)]:
            D=np.column_stack([X,np.ones(len(X))])[:,:n]
            def obj(w, D=D, Y=Y):
                z=D@w
                return np.sum(np.logaddexp(0,z)-Y*z),D.T@(expit(z)-Y)
            fit=minimize(obj,[1.,0.][:n],jac=True,bounds=[(1e-9,None),(None,None)][:n])
            assert fit.success,fit.message
            scores[m][t]=expit(x[t]*fit.x[0]+(fit.x[-1] if n==2 else 0))
        scores['isotonic'][t]=IsotonicRegression(out_of_bounds='clip').fit(X,Y).predict(x[t])
    for m,s in scores.items():
        assert np.all((s>=0)&(s<=1))
        pred[model+'_'+m]=s
        for k in range(6):
            t=fold==k if k else fold>0
            S,Y=s[t],y[t]
            ece=np.abs(np.bincount(np.minimum((S*15).astype(int),14),weights=S-Y)).sum()/len(Y)
            stats.append([model,m,k,len(Y),sum(Y),np.mean((S-Y)**2),ece,average_precision_score(Y,S),roc_auc_score(Y,S)])
            if not k:
                print(model, m, np.round(stats[-1][-4:], 6))
save('metrics','model method fold_zero_pooled n positives brier ece15 average_precision roc_auc',stats)
save('predictions','function_id project fold label '+' '.join(pred),zip(ids,g,fold,y,*pred.values(), strict=False))
