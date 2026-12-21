"""Verify original train/validation cohorts and stratify class weighting by graph size."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

here=Path(__file__).resolve().parent
pilot=Path('artifacts/pilots/stability42/data')
root=Path('artifacts/cpg/primevul_project_disjoint')
weights=json.loads(Path('artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16/training_history.json').read_bytes())
hist=collections.Counter()
ids=set()
projects=set()
for split in ('train','valid'):
    index={row['function_id']:row for row in map(json.loads,(pilot/(split+'.ids.jsonl')).open())}
    raw=Path('data/primevul/project_split/primevul_'+split+'.jsonl')
    with raw.open('rb') as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == json.loads((root / split / "coverage.json").read_bytes())["source_sha256"]
        )
    with raw.open('rb') as f:
        source={r['idx']:(r['target'],r['project'].casefold().strip(),i) for i,r in enumerate(map(json.loads,f),1)}
    names={value[1] for value in source.values()}
    assert not projects & names
    projects.update(names)
    count=0
    seen=set()
    for path in sorted((root/split).glob('graph-shard-*.jsonl')):
        with path.open('rb') as f:
            for line in f:
                head,rest=line.split(b',"graph":',1)
                graph,tail=rest.split(b',"language":',1)
                meta=json.loads(head+b',"language":'+tail)
                fid=meta['function_id']
                assert meta['split']==split and fid not in ids
                ids.add(fid)
                label,_,num=source[fid]
                assert meta['line']==num and graph.startswith(b'{"label":'+str(label).encode()+b',')
                n=meta['pruning']['original_nodes']
                group=next(c for c in [32,128,256,512,1024,10000000] if n<=c)
                for k in ('all',group):
                    hist[split,'full',k,label]+=1
                if fid in index:
                    item=index[fid]
                    assert (item['split'],item['target'],item['graph_index'])==(split,label,count)
                    seen.add(fid)
                    for k in ('all',group):
                        hist[split,'pilot',k,label]+=1
                count+=1
    assert seen==set(index)
assert math.isclose(hist['train','full','all',0]/hist['train','full','all',1],weights['pos_weight'])
with (here/'cohorts.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','cohort','upper_node_bound','negative','positive','prevalence','weighted_positive_share'])
    for split in ('train','valid'):
        for cohort in ('full','pilot'):
            weight=hist['train',cohort,'all',0]/hist['train',cohort,'all',1]
            for size in ['all',32,128,256,512,1024,10000000]:
                neg,pos=[hist[split,cohort,size,label] for label in (0,1)]
                w.writerow(
                    [
                        split,
                        cohort,
                        size,
                        neg,
                        pos,
                        pos / (pos + neg),
                        pos * weight / (pos * weight + neg) if split == "train" else "",
                    ]
                )
print(len(ids),'verified graph IDs',len(projects),'projects')
