import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_curve

out=Path(__file__).resolve().parent
rows=list(csv.DictReader((out/'functions.csv').open()))
def num(k):
    return np.array([float(r[k]) for r in rows])

y=num('label').astype(int)
s=num('probability')
pos=y==1
neg=~pos
p=np.array([r['project'] for r in rows])
lines=num('lines')
nodes=num('nodes')
flag=num('decision')==1
trunc=np.array([r['truncated']=='True' for r in rows])
pruned=np.array([r['pruned']=='True' for r in rows])
assert np.array_equal(s>=.6477982401847839,flag)
assert sum(pos&~flag)==212 and sum(neg&flag)==709
info={}
for name,x in [('lines',lines),('nodes',nodes),('def_use',num('def_use')),('score',s)]:
    f,t,_=roc_curve(y,x,drop_intermediate=False)
    info[name]=dict(ap=average_precision_score(y,x),recall5=max(t[f<=.05]),
                    negative_spearman=spearmanr(x[neg],s[neg]).statistic)
for group,mask in [('FN',pos&~flag),('TP',pos&flag),('FP',neg&flag),('TN',neg&~flag)]:
    info[group]=dict(n=int(sum(mask)),median_lines=float(np.median(lines[mask])),median_nodes=float(np.median(nodes[mask])),
                     truncated=int(sum(mask&trunc)),pruned=int(sum(mask&pruned)),neither=int(sum(mask&~trunc&~pruned)),
                     **{k:int(num(k)[mask].sum()) for k in ['fully_lost','partial','remaining12','extra_chunks']})
for project in ['qemu','imagemagick','imagemagick6','others']:
    mask=(p==project) if project!='others' else ~np.isin(p,['qemu','imagemagick','imagemagick6'])
    info[project]=dict(negative_size_r=spearmanr(nodes[neg&mask],s[neg&mask]).statistic)
    for category,b in [('small',nodes<=512),('large',nodes>512)]:
        info[project][category]=[int(sum(mask&b&a)) for a in (pos&flag,pos&~flag,neg&flag,neg&~flag)]
for group in ('truncated','pruned','indexed','loop','many_branches','many_calls','switch','memory_call'):
    present=np.array([r[group]=='True' for r in rows])
    # Standardize to the exposed population within project and coarse size bands.
    results=[]
    for label in (pos,neg):
        totals=np.zeros(3)
        for pr in set(p):
            for band in range(6):
                m=(p==pr)&label&(np.searchsorted([32,128,256,512,1024],nodes)==band)
                if (present&m).any() and (~present&m).any():
                    count=int(sum(m&present))
                    totals += [count,flag[present&m].sum(),count*flag[~present&m].mean()]
        results.append(totals.tolist())
    info['matched_'+group]=results
print(json.dumps(info))
(out/'diagnostics.json').write_text(json.dumps(info,indent=2))
