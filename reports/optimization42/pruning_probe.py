"""Measure retained relations with the pre-recovery extractor on validation positives."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path('artifacts/cpg_audit_v2/baseline').resolve()))
from backend.ml.graphs import extraction as ex

out=Path(__file__).resolve().parent
baseline=Path('artifacts/cpg_audit_v2/baseline').resolve()
assert baseline in Path(ex.__file__).parents

def read(p):
    with p.open('rb') as f:
        for line in f:
            yield json.loads(line)


def counts(g,tag):
    types=Counter(e.type for e in g.edges)
    return {tag+'_nodes':len(g.nodes),tag+'_edges':len(g.edges),tag+'_defuse':types['DEF_USE'],
            tag+'_branch':types['CFG_TRUE']+types['CFG_FALSE'],
            tag+'_anchors':types['AST_CFG']+types['AST_DFG'],
            tag+'_return':types['CFG_RETURN']}

pred=Path('artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16/validation_epoch_01.csv')
with pred.open() as f:
    scores={int(r['function_id']):float(r['probability']) for r in csv.DictReader(f) if int(r['label'])}
src={r['idx']:r for r in read(Path('data/primevul/project_split/primevul_valid.jsonl')) if r['target']}
rows=[]
for shard in sorted(Path('artifacts/cpg/primevul_project_disjoint/valid').glob('graph-shard-*.jsonl')):
    for record in read(shard):
        fid=record['function_id']
        if fid not in scores:
            continue
        row=src[fid]
        raw=ex.extract_function(row['func'],row.get('language'),1,coarsen=True).graph
        current,report=ex.prune_cpg(raw,ex.GraphLimits())
        assert current.model_dump(mode='json')==record['graph']
        alt,new=ex.prune_cpg(raw,ex.GraphLimits(max_nodes=1024,max_edges=4096))
        rows.append(dict(function_id=fid,hit=int(scores[fid]>=0.6477982401847839),
                         pruned=int(report.truncated),pruned1024=int(new.truncated),
                         **counts(raw,'original'),**counts(current,'current'),**counts(alt,'larger')))
assert len(rows)==445
with (out/'pruning.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for hit in [0,1]:
    a=[r for r in rows if r['hit']==hit and r['pruned']]
    print(hit,len(a),{k:sum(r[k] for r in a) for k in rows[0] if k!='function_id'})
