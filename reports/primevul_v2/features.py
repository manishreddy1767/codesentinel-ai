"""Build an independent, resumable v2 feature store from verified v1 hits."""
import ctypes
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from itertools import batched
from pathlib import Path
from zlib import crc32

import torch

from artifacts.features.primevul_project_disjoint import cache as pipeline
from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
from backend.ml.embeddings.embedding_cache import (
    EmbeddingCache,
    _checksum,
    _decode,
    _digest,
    _graph_hash,
    _json,
    _tokenizer_hash,
)
from backend.ml.graphs import GraphRecord, NodeTypeVocabulary
from backend.ml.graphs.relations import RELATION_IDS, REVERSE_RELATION_IDS
from backend.ml.graphs.shards import _INDEX

from .build import FEATURES, OUTPUT, SPLITS, STORE, V1, digest, original, put


def pairs(s):
    path=STORE/s
    with (OUTPUT/(s+'.jsonl')).open('rb') as m,original.source(s).open('rb') as src:
        line=0
        for file in sorted(path.glob('graph-shard-*.jsonl')):
            with file.open('rb') as f,file.with_suffix('.idx').open('rb') as idx:
                while entry:=idx.read(_INDEX.size):
                    offset,size,crc=_INDEX.unpack(entry)
                    assert f.tell()==offset
                    raw=f.read(size)
                    assert len(raw)==size and crc32(raw)==crc
                    rec=GraphRecord.model_validate_json(raw)
                    item=json.loads(next(m))
                    assert (rec.split, rec.function_id, rec.line, rec.graph.label) == (
                        s,
                        item["function_id"],
                        item["source_line"],
                        item["label"],
                    )
                    assert rec.line>line
                    while line<rec.line:
                        source=next(src)
                        line+=1
                    row=json.loads(source)
                    code=row['func']
                    assert (row["idx"], row["target"], row["project"].strip().casefold()) == (
                        rec.function_id,
                        rec.graph.label,
                        item["project"],
                    )
                    assert hashlib.sha256(rec.graph.model_dump_json().encode()).hexdigest()==item['graph_sha256']
                    assert hashlib.sha256(code.encode()).hexdigest()==item['source_sha256']
                    yield item,rec,code
                assert not f.read(1)
        assert not m.read(1)

QUERY = (
    "SELECT key,plain,guided,t.checksum,e.checksum,payload FROM tokens t JOIN node_embeddings e ON "
    "t.key=e.fingerprint WHERE i=?"
)


def inspect(row,key,rec,stats):
    if not row or row[0] != key:
        raise ValueError(f"key mismatch {rec.function_id}")
    _,p,g,cs,es,data=row
    assert cs==_checksum(key,p+b'\n'+g) and es==_checksum(key,data)
    result=_decode(data,tuple(n.id for n in rec.graph.nodes),768)
    for name,blob in [('plain',p),('guided',g)]:
        t=json.loads(blob)
        assert (t['function_id'],t['split'],t['target'])==(rec.function_id,rec.split,rec.graph.label)
        assert 1<=len(t['chunks'])<=8
        stats[name+'_chunks']+=len(t['chunks'])
        stats[name+'_truncated']+=int(t['truncated'])
    assert t['truncated']==result.truncated
    dfg={n.id for n in rec.graph.nodes if n.graph_type=='DFG'}
    for c in t['chunks']:
        n=len(c['node_ids'])
        assert n==len(c['dfg_to_code'])==len(c['dfg_to_dfg'])
        assert 2<=len(c['input_ids'])<=512-n and set(c['node_ids'])<=dfg
        assert all(1<=left<r<len(c['input_ids']) for left,r in c['dfg_to_code'])
        assert all(0<=i<n for links in c['dfg_to_dfg'] for i in links)
    stats['matched']+=int(result.matched.sum())
    stats['nodes']+=len(rec.graph.nodes)
    stats['edges']+=len(rec.graph.edges)
    stats['positives']+=int(rec.graph.label)
    stats['unknown']+=vocab.encode(rec.graph).count(0)
    stats['verified']+=1
    return len(p)+len(g),len(data)

def generate(s):
    assert s in SPLITS
    account=json.loads((OUTPUT/'summary.json').read_bytes())[s]
    assert digest(OUTPUT/(s+'.jsonl'))==account['sha256']
    assert digest(original.source(s))==account['source_sha256']
    folder=FEATURES/'development'
    path=folder/(s+'.sqlite3')
    old=V1/'development'/(s+'.sqlite3')
    wal=Path(str(old)+'-wal')
    assert not wal.exists() or not wal.stat().st_size
    cache=EmbeddingCache(path,pipeline.encoder)
    stats=Counter()
    start=time.monotonic()
    with (
        closing(sqlite3.connect(old.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as prior,
        closing(sqlite3.connect(path)) as db,
    ):
        expected=json.loads(prior.execute('SELECT spec FROM metadata WHERE id=1').fetchone()[0])
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, spec TEXT)')
        db.execute(
            "CREATE TABLE IF NOT EXISTS tokens (i INTEGER PRIMARY KEY,key TEXT UNIQUE,plain BLOB,guided "
            "BLOB,checksum BLOB)"
        )
        for block in batched(pairs(s),pipeline.GROUP):
            if not stats['verified']:
                _,rec,code=block[0]
                base=json.loads(cache.fingerprint(code,rec,**pipeline.OPTIONS))
                base['configuration']=_digest(dict(original=base['configuration'],compute='fp16',pool='fp32-mean',group=pipeline.GROUP,batch=pipeline.BATCH,version=1))
                spec=dict(model=base['model'],tokenizer=base['tokenizer'],configuration=base['configuration'],
                          plain_tokenizer=_tokenizer_hash(pipeline.plain),split=s,manifest=account['old_manifest'],
                          source=account['source_sha256'],options=pipeline.OPTIONS,vocabulary=digest(FEATURES/'node_types.json'),
                          pipeline=digest(Path(pipeline.__file__)))
                if spec != expected:
                    raise ValueError({k: (v, expected.get(k)) for k, v in spec.items() if v != expected.get(k)})
                spec.update(manifest=account['sha256'],migration='v2')
                with db:
                    db.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)", (_json(spec),))
                assert db.execute('SELECT spec FROM metadata').fetchone()[0]==_json(spec)
                print(s,'v1 metadata match',flush=True)
            jobs=[]
            pending=[]
            inserts=[]
            for i,(item,r,code) in enumerate(block,stats['verified']):
                assert i==item['graph_index']
                key=_json(dict(base,function_id=r.function_id,source=item['source_sha256'],graph=_graph_hash(r)))
                reuse=item['status']=='same'
                jobs.append((i,key,r,reuse))
                existing=db.execute('SELECT key FROM tokens WHERE i=?',(i,)).fetchone()
                if existing:
                    assert existing[0]==key
                    stats['resumed']+=1
                    continue
                if reuse:
                    row=prior.execute(QUERY,(item['v1_index'],)).fetchone()
                    inspect(row,key,r,Counter())
                    inserts.append((i,*row))
                else:
                    if item['v1_index'] is not None:
                        previous = json.loads(
                            prior.execute("SELECT key FROM tokens WHERE i=?", (item["v1_index"],)).fetchone()[0]
                        )
                        assert previous['function_id']==r.function_id and previous['graph']!=json.loads(key)['graph']
                    alignment=align_cpg_to_bpe(code,r.graph,pipeline.encoder.tokenizer,**pipeline.OPTIONS)
                    p,g=pipeline.tokens(r,code,alignment)
                    pending.append((i,key,p,g,alignment))
            for (i,key,p,g,a),payload in zip(pending,pipeline.encode([t[-1] for t in pending]),strict=True):
                out=_decode(payload,tuple(n.id for n in block[i-jobs[0][0]][1].graph.nodes),768)
                assert out.token_counts.tolist()==[len(n.tokens) for n in a.nodes]
                assert out.truncated_mask.tolist()==[n.truncated for n in a.nodes]
                inserts.append((i,key,p,g,_checksum(key,p+b'\n'+g),_checksum(key,payload),payload))
            with db:
                for i,key,p,g,tc,ec,payload in sorted(inserts):
                    db.execute('INSERT INTO tokens VALUES (?,?,?,?,?)',(i,key,p,g,tc))
                    db.execute('INSERT INTO node_embeddings VALUES (?,?,?)',(key,ec,payload))
                for i,key,r,reuse in jobs:
                    row=db.execute(QUERY,(i,)).fetchone()
                    token_bytes,emb_bytes=inspect(row,key,r,stats)
                    tag='reused' if reuse else 'generated'
                    stats[tag]+=1
                    stats[tag+'_token_bytes']+=token_bytes
                    stats[tag+'_embedding_bytes']+=emb_bytes
            if stats['verified']%1024==0 or stats['verified'] in (64,account['included']):
                info=dict(stats,elapsed=round(time.monotonic()-start,1),peak_mib=torch.cuda.max_memory_allocated()/2**20,bytes=path.stat().st_size)
                put(folder/(s+'.progress.json'),info)
                if stats["verified"] % 10240 == 0 or stats["verified"] == 64:
                    print(s, stats["verified"], stats["generated"], info["elapsed"], flush=True)
        assert (
            stats["verified"]
            == account["included"]
            == db.execute("SELECT count(*) FROM tokens").fetchone()[0]
            == db.execute("SELECT count(*) FROM node_embeddings").fetchone()[0]
        )
        assert stats['reused']==account['same'] and stats['positives']==account['positive'] and stats['unknown']==0
        assert db.execute('PRAGMA quick_check').fetchone()==('ok',)
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        for field,name in [('plain','codebert'),('guided','graphcodebert')]:
            dest=folder/name/f'primevul_{s}_chunked.jsonl'
            dest.parent.mkdir(exist_ok=True)
            tmp=dest.with_suffix('.partial')
            h=hashlib.sha256()
            with tmp.open('wb') as f:
                for row, in db.execute(f'SELECT {field} FROM tokens ORDER BY i'):
                    f.write(row+b'\n')
                    h.update(row+b'\n')
            assert digest(tmp)==h.hexdigest()
            tmp.replace(dest)
            spec[name+'_sha256']=h.hexdigest()
    info.update(spec=spec,bytes=path.stat().st_size,elapsed=round(time.monotonic()-start,1),database_sha256=digest(path))
    put(folder/(s+'.verified.json'),info)
    print(s,'complete',stats,flush=True)

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert __debug__ and power(0x80000001)
    try:
        vocab=NodeTypeVocabulary.load(FEATURES/'node_types.json')
        assert json.loads((FEATURES / "relations.json").read_bytes()) == dict(
            forward=dict(RELATION_IDS), reverse=dict(REVERSE_RELATION_IDS)
        )
        pipeline.plain=pipeline.AutoTokenizer.from_pretrained('microsoft/codebert-base',local_files_only=True,use_fast=True)
        pipeline.encoder=pipeline.FrozenGraphCodeBERT.from_pretrained(device='cuda',chunk_batch_size=pipeline.BATCH)
        pipeline.encoder.encoder.half()
        assert not pipeline.encoder.encoder.training and not any(
            p.requires_grad for p in pipeline.encoder.encoder.parameters()
        )
        for s in sys.argv[1:] or SPLITS:
            assert s in SPLITS
            while not (STORE / s / "fingerprints.json").exists():
                time.sleep(10)
            generate(s)
    finally:
        power(0x80000000)
