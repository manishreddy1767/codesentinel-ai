"""Materialize the five integer structural columns and validate every graph."""
import ctypes
import json
import time
from collections import Counter

import numpy as np

from backend.ml.graphs import NodeTypeVocabulary, encode_edges, structural_features
from backend.ml.graphs.features import NodeFeatures

from .build import FEATURES, OUTPUT, SPLITS, STORE, digest, put
from .features import pairs

dest=FEATURES/'development'
def run(s):
    account=json.loads((OUTPUT/'summary.json').read_bytes())[s]
    vocab=NodeTypeVocabulary.load(FEATURES/'node_types.json')
    stats=Counter()
    by_label=Counter()
    directory=STORE/s
    hashes=json.loads((directory/'fingerprints.json').read_bytes())
    assert all(digest(directory/name)==h for name,h in hashes.items())
    path=dest/(s+'.structural.i32')
    tmp=path.with_suffix('.partial')
    meta=[]
    with tmp.open('wb') as f:
        for i,(item,r,src) in enumerate(pairs(s)):
            assert item['graph_index']==i
            graph=r.graph
            n,e=len(graph.nodes),len(graph.edges)
            assert n<=512 and e<=2048 and r.pruning.kept_nodes==n and r.pruning.kept_edges==e
            length=len(src.encode())
            assert all(not node.span or node.span.end_byte<=length for node in graph.nodes)
            assert {'FUNCTION_ENTRY','FUNCTION_EXIT'}<={node.type for node in graph.nodes}
            x=np.asarray(structural_features(graph,vocab),dtype='<i4')
            assert x.shape==(n,5) and x.min()>=0 and x[:,0].min()>0
            assert x[:,2].sum()==x[:,3].sum()==e
            relations=encode_edges(graph,add_reverse=True)
            assert len(relations)==2*e
            assert all((a.source,a.target,a.relation_id+17)==(b.target,b.source,b.relation_id)
                       and 0<=a.source<n and 0<=a.target<n and 0<=a.relation_id<17
                       for a,b in zip(relations[:e],relations[e:], strict=False))
            meta.append((r.function_id,stats['nodes'],n,e,int(graph.label)))
            f.write(x.tobytes())
            stats.update(nodes=n,edges=e,count=1,pruned=int(r.pruning.truncated))
            by_label[str(int(graph.label))]+=1
            if (i + 1) % 25000 == 0:
                print(s, i + 1, flush=True)
    assert stats['count']==account['included'] and by_label['1']==account['positive']
    assert tmp.stat().st_size==20*stats['nodes']
    tmp.replace(path)
    index=dest/(s+'.index.npy')
    np.save(index,np.asarray(meta,dtype='<i8'),allow_pickle=False)
    report=dict(stats,format_version=2,labels=by_label,shape=[stats['nodes'],5],dtype='<i4',
                columns=NodeFeatures._fields,index_columns=['id','node_offset','nodes','edges','label'],
                manifest=account['sha256'],structural_sha256=digest(path),index_sha256=digest(index))
    put(dest/(s+'.structural.json'),report)
    print(s,report,flush=True)

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert __debug__ and power(0x80000001)
    try:
        for s in SPLITS:
            while not (STORE / s / "fingerprints.json").exists():
                time.sleep(10)
            run(s)
    finally:
        power(0x80000000)
