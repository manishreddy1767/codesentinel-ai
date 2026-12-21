"""Read-only integrity and batching audit for development splits."""
import ctypes
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from backend.ml.graphs.batching import GraphBudgetBatchSampler
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.graphs.vocabulary import NodeTypeVocabulary

from .build import FEATURES, OUTPUT, SPLITS, STORE, V1, digest, original, put

DEST=Path(__file__).resolve().parent
DEV=FEATURES/'development'

def read(p):
    return json.loads(p.read_bytes())

class Sizes:
    def __init__(self,index,width):
        self.index=index
        self.width=width
    def __len__(self):
        return len(self.width)
    def graph_size(self,i):
        return int(self.index[i,2]),2*int(self.index[i,3])
    def sequence_width(self,i):
        return self.width[i]

def plan(sizes,s,name):
    hybrid=name=='hybrid-rgcn'
    config=read(Path('artifacts/checkpoints/rtx4050')/name/'seed42/bf16/profile.json')['options']
    size=config['batch-size' if s=='train' else 'eval-batch-size']
    bucket=(size*config['grad-accum'] if s=='train' else 128) if hybrid else None
    def batches():
        return list(GraphBudgetBatchSampler(sizes,max_nodes=config['max-nodes'],max_edges=config['max-edges'],
                                          max_graphs=size,shuffle=s=='train',seed=42,bucket_size=bucket))
    b=batches()
    assert b==batches() and sorted(i for part in b for i in part)==list(range(len(sizes)))
    assert all(len(part)<=size and sum(sizes.graph_size(i)[0] for i in part)<=config['max-nodes']
               and sum(sizes.graph_size(i)[1] for i in part)<=config['max-edges'] for part in b)
    return b,dict(count=len(b),sha256=hashlib.sha256(json.dumps(b,separators=(',',':')).encode()).hexdigest())

def immutable(path):
    wal=Path(str(path)+'-wal')
    assert not wal.exists() or not wal.stat().st_size
    return closing(sqlite3.connect(path.resolve().as_uri()+'?immutable=1&mode=ro',uri=True))

def verify(s):
    assert s in SPLITS
    account=read(OUTPUT/'summary.json')[s]
    info=read(DEV/(s+'.verified.json'))
    spec=info['spec']
    struct=read(DEV/(s+'.structural.json'))
    manifest=OUTPUT/(s+'.jsonl')
    assert digest(manifest)==spec['manifest']==struct['manifest']==account['sha256']
    assert digest(original.source(s))==spec['source']==account['source_sha256']
    assert info['verified']==struct['count']==account['included']
    assert info['nodes']==struct['nodes'] and info['edges']==struct['edges']
    assert info['positives']==account['positive'] and not info['unknown']
    assert info['generated']==account['recovered']+account['changed']
    assert info['reused']==account['same']
    path=DEV/(s+'.sqlite3')
    assert digest(path)==info['database_sha256']
    for ext,key in [('index.npy','index_sha256'),('structural.i32','structural_sha256')]:
        assert digest(DEV/(s+'.'+ext))==struct[key]
    mat=np.memmap(DEV/(s+'.structural.i32'),mode='r',dtype='<i4',shape=tuple(struct['shape']))
    index=np.load(DEV/(s+'.index.npy'),allow_pickle=False)
    assert (index[:,1]==np.cumsum(index[:,2])-index[:,2]).all()
    assert len(index)==info['verified'] and index[:,2].sum()==len(mat)
    paths=[DEV/name/f'primevul_{s}_chunked.jsonl' for name in ('codebert','graphcodebert')]
    for p in paths:
        assert digest(p) == spec[p.parent.name + "_sha256"]
    widths=[]
    seen=set()
    projects=set()
    hits=0
    with (
        immutable(path) as db,
        immutable(V1 / "development" / path.name) as prior,
        manifest.open("rb") as m,
        paths[0].open("rb") as p,
        paths[1].open("rb") as g,
    ):
        sql='SELECT key,t.checksum,e.checksum FROM tokens t JOIN node_embeddings e ON t.key=e.fingerprint WHERE i=?'
        for i, (item, code, guided, ix) in enumerate(
            zip(map(json.loads, m), map(json.loads, p), map(json.loads, g), index, strict=True)
        ):
            fid,_,_,_,y=map(int,ix)
            assert fid==item['function_id'] and y==item['label'] and fid not in seen
            seen.add(fid)
            projects.add(item['project'])
            for row in (code,guided):
                assert (row['function_id'],row['split'],row['target'])==(fid,s,y)
            width=max(len(c['input_ids'])+len(c['node_ids']) for c in guided['chunks'])
            assert width<=512 and all(1<=len(chunk)<=512 for chunk in code['chunks'])
            widths.append(width)
            if item['status']=='same':
                old=prior.execute(sql,(item['v1_index'],)).fetchone()
                assert old and db.execute(sql,(i,)).fetchone()==old
                hits+=1
            if (i + 1) % 25000 == 0:
                print(s, "audited", i + 1, flush=True)
    with (STORE/s/'failures.jsonl').open('rb') as failures:
        excluded={r['project'].strip().casefold() for r in map(json.loads,failures)}
    assert len(projects | excluded)==account['projects']
    assert hits==info['reused']
    print(s,'represented',len(projects),'excluded only',len(excluded-projects),'hits',hits,flush=True)
    sizes=Sizes(index,widths)
    ds=LazyPyGDataset(STORE/s,path,NodeTypeVocabulary.load(FEATURES/'node_types.json'),split=s,add_reverse=True,semantic_dim=768)
    assert len(ds)==len(index)
    for i in np.linspace(0,len(ds)-1,32,dtype=int):
        data=ds[int(i)]
        fid,offset,n,e,y=map(int,index[i])
        assert data.function_id==fid and data.y.item()==y and data.x.shape==(n,773)
        assert np.array_equal(data.x[:,768:].numpy(),mat[offset:offset+n])
    plans={name:plan(sizes,s,name)[1] for name in ('gatv2','hybrid-rgcn')}
    print(s,plans,flush=True)
    put(DEST/(s+'.audit.json'),dict(account=account,features=info,structure=struct,plans=plans,
        verified_hits=hits,represented_projects=len(projects),excluded_only_projects=sorted(excluded-projects)))
    return seen,projects

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert __debug__ and power(0x80000001)
    try:
        ids,projects=set(),set()
        for s in sys.argv[1:] or SPLITS:
            assert s in SPLITS
            a,b=verify(s)
            assert not ids.intersection(a) and not projects.intersection(b)
            ids.update(a)
            projects.update(b)
    finally:
        power(0x80000000)
