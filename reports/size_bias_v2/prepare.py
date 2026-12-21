"""Deterministic, bounded PrimeVul v2 development cohorts."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path('artifacts/primevul_v2')
DEV=ROOT/'features/development'
OUT=Path('reports/size_bias_v2')
WORK=Path('artifacts/pilots/size_bias_v2')
N=2048
V=4096
SEED=42
LIMITS=[32,128,256,512,1024]
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    tmp=(OUT/name).with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT/name)
def data(s):
    assert s in ('train','valid')
    m=ROOT/'manifests'/(s+'.jsonl')
    assert sha(m)==json.loads(Path('reports/primevul_v2',s+'.audit.json').read_bytes())['account']['sha256']
    d=ROOT/'cpg'/s
    def raw():
        for p in sorted(d.glob('graph-shard-*.jsonl')):
            with p.open('rb') as f:
                for line in f:
                    head,body=line.split(b',"graph":',1)
                    graph,tail=body.rsplit(b',"language":',1)
                    yield json.loads(head+b',"language":'+tail)
    src=Path('data/primevul/project_split/primevul_'+s+'.jsonl')
    sizes={}
    with src.open('rb') as f:
        for row in map(json.loads,f):
            code=row['func']
            sizes[row['idx']]=(len(code.encode()),len(code.splitlines()))
    result=[]
    with m.open('rb') as mf:
        for i,(item,rec) in enumerate(zip(map(json.loads,mf),raw(),strict=True)):
            fid=item['function_id']
            assert i==item['graph_index'] and item['split']==rec['split']==s and fid==rec['function_id']
            p=rec['pruning']
            n=p['original_nodes']
            result.append(dict(i=i,id=fid,project=item['project'],label=item['label'],nodes=n,
                               edges=p['original_edges'],kept=p['kept_nodes'],group=int(np.searchsorted(LIMITS,n)),
                               bytes=sizes[fid][0],lines=sizes[fid][1],status=item['status']))
    write(s+'.csv',result)
    return result

def sample(rows,count,rng):
    # Systematic sampling with a midpoint start and random order within strata.
    a=sorted(rows,key=lambda r:(r['label'],r['group'],r['project'],rng.random()))
    return [a[int((j+.5)*len(a)/count)] for j in range(count)]

def main():
    rng=np.random.default_rng(SEED)
    val=data('valid')
    train=data('train')
    assert not set(r['id'] for r in val)&set(r['id'] for r in train)
    assert not set(r['project'] for r in val)&set(r['project'] for r in train)
    valid=sample(val,V,rng)
    natural=sample(train,N,rng)
    pos=[r for r in natural if r['label']]
    bins=Counter(r['group'] for r in pos)
    n=N-len(pos)
    selected={r['id'] for r in natural}
    quotas=[n*bins[i]/len(pos) for i in range(6)]
    q=[int(v) for v in quotas]
    for j in sorted(range(6), key=lambda i: q[i] - quotas[i])[: n - sum(q)]:
        q[j] += 1
    candidates=[]
    random_neg=[]
    for j,k in enumerate(q):
        pool=[r for r in train if not r['label'] and r['id'] not in selected and r['group']==j]
        rng.shuffle(pool)
        assert len(pool)>=2*k
        candidates.extend(pool[:2*k])
        random_neg.extend(pool[:k])
    def indices(rows):return sorted(r['i'] for r in rows)
    cohorts=dict(natural=indices(natural),stratified=indices(pos+random_neg),valid=indices(valid),
                 candidates=indices(candidates),quota=q,positive=indices(pos))
    for name,indices_ in cohorts.items():
        if name != "quota":
            assert len(indices_) == len(set(indices_))
    assert len(pos)==59 and sum(r['label'] for r in valid)==125
    print(len(pos),bins,q,len(valid),flush=True)
    (OUT/'cohorts.json').write_text(json.dumps(cohorts,sort_keys=True))
if __name__ == "__main__":
    main()
