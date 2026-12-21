"""Read only archived train and validation inputs. Run from the project root."""
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path.cwd()))
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from transformers import AutoTokenizer

from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
from backend.ml.embeddings.embedding_cache import _checksum, _decode, _graph_hash
from backend.ml.graphs.extraction import get_parser
from backend.ml.graphs.schema import GraphRecord

OUT=Path(__file__).resolve().parent

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def csvrows(p):
    with p.open(encoding='utf8') as f:
        yield from csv.DictReader(f)

def jsonrows(p):
    with p.open('rb') as f:
        for line in f:
            yield json.loads(line)

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def span_bin(n,cuts):
    lo=1
    for c in cuts:
        if n <= c:
            return f"{lo}-{c}"
        lo=c+1
    return f'{lo}+'

def shapes(code,lang):
    root=get_parser(lang,code).parse(code.encode()).root_node
    counts=Counter()
    todo=[root]
    while todo:
        n=todo.pop()
        counts[n.type]+=1
        todo.extend(n.named_children)
    return dict(pointer=bool(counts['pointer_expression']+counts['pointer_declarator']),
        indexed=bool(counts['subscript_expression']),many_calls=counts['call_expression']>=5,
        loop=any(counts[t] for t in ('for_statement','while_statement','do_statement','for_range_loop')),
        many_branches=counts['if_statement']>=5, switch=bool(counts['switch_statement']),
        goto=bool(counts['goto_statement']), macro=any(k.startswith('preproc_') for k in counts),
        memory_call=bool(re.search(r'\b(?:memcpy|memmove|memset|malloc|calloc|realloc|free|strcpy|strncpy)\s*\(',code)),
        parse_error=root.has_error)

def audit():
    root=Path('artifacts/cpg/primevul_project_disjoint')
    dev=Path('artifacts/features/primevul_project_disjoint/development')
    ck=Path('artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16')
    hashes=json.loads(Path('reports/ensemble_validation/sha256.json').read_bytes())
    source=Path('data/primevul/project_split/primevul_valid.jsonl')
    pred=ck/'validation_epoch_01.csv'
    assert digest(source)==hashes['source'] and digest(pred)==hashes['hybrid']
    assert digest(ck/'best_codebert.pt')==hashes['hybrid_checkpoint']
    valid={r['idx']:r for r in jsonrows(source)}
    assert len(valid)==22381
    projects={r['project'].strip().casefold() for r in valid.values()}
    train=Path('data/primevul/project_split/primevul_train.jsonl')
    totals=Counter()
    trprojects=set()
    for r in jsonrows(train):
        assert r['idx'] not in valid
        trprojects.add(r['project'].strip().casefold())
        totals[r['target']]+=1
    assert not projects & trprojects
    for split in ('train','valid'):
        ids=list(jsonrows(Path('artifacts/pilots/stability42/data')/(split+'.ids.jsonl')))
        assert all(r['split']==split and (r['function_id'] in valid)==(split=='valid') for r in ids)
    print('Isolation',len(trprojects),len(projects),totals,flush=True)
    db=sqlite3.connect((dev/'valid.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('pragma query_only=ON')
    tok=AutoTokenizer.from_pretrained('microsoft/graphcodebert-base',local_files_only=True,use_fast=True)
    records = (
        GraphRecord.model_validate_json(line)
        for p in sorted((root / "valid").glob("graph-shard-*.jsonl"))
        for line in p.open("rb")
    )
    nested=csvrows(Path('reports/nested_thresholds/decisions.csv'))
    rows=[]
    for i,(p,rec,o) in enumerate(zip(csvrows(pred),records,nested,strict=True)):
        fid=rec.function_id
        r=valid[fid]
        assert str(fid)==p['function_id']==o['function_id'] and p['split']==rec.split=='valid'
        assert r['target']==int(p['label'])==rec.graph.label==int(o['label'])
        key, checksum, payload = db.execute(
            "SELECT key,e.checksum,payload FROM tokens t JOIN node_embeddings e ON t.key=e.fingerprint WHERE i=?", (i,)
        ).fetchone()
        data=json.loads(key)
        code=r['func']
        assert data['function_id']==fid and data['source']==hashlib.sha256(code.encode()).hexdigest()
        assert data['graph']==_graph_hash(rec) and _checksum(key,payload)==checksum
        emb=_decode(payload,tuple(n.id for n in rec.graph.nodes),768)
        mask=emb.truncated_mask
        lost=int((mask & ~emb.matched).sum())
        pr=rec.pruning
        chunk12=0
        extra=0
        if emb.truncated and r['target']:
            alt=align_cpg_to_bpe(code,rec.graph,tok,max_length=512,overlap=128,max_chunks=12)
            chunk12=int(alt.truncated)
            extra=len(alt.chunks)-8
        s=shapes(code,rec.language)
        cwe=r.get('cwe')
        if isinstance(cwe, list):
            cwe = "|".join(map(str, cwe))
        rows.append(dict(function_id=fid,project=r['project'].casefold(),cwe=cwe or 'unknown',
            label=r['target'],probability=float(p['probability']),decision=int(float(p['probability'])>=0.6477982401847839),
            robust=int(o['robust_5_hybrid']),lines=len(code.splitlines()),nodes=pr.original_nodes,
            edges=pr.original_edges,dropped_nodes=pr.dropped_nodes,dropped_edges=pr.dropped_edges,
            pruned=pr.truncated,truncated=emb.truncated,token_loss=bool(mask.any()),fully_lost=lost,
            partial=int(mask.sum())-lost,remaining12=chunk12,extra_chunks=extra,
            def_use=sum(e.type=='DEF_USE' for e in rec.graph.edges),**s))
        if i % 2500 == 0:
            print(i, flush=True)
    db.close()
    assert len(rows)==len(set(r['function_id'] for r in rows))==14876
    assert sum(r['truncated'] for r in rows)==747
    assert sum(r['pruned'] for r in rows)==685
    save('functions',rows)
    return rows

def breakdown(rows):
    for r in rows:
        r['length']=span_bin(r['lines'],[10,30,60,120])
        r['graph']=span_bin(r['nodes'],[32,128,256,512,1024])
        r["loss"] = (
            "both"
            if r["truncated"] and r["pruned"]
            else "tokens"
            if r["truncated"]
            else "pruning"
            if r["pruned"]
            else "neither"
        )
        r['flow']=span_bin(r['def_use']+1,[1,11,51])
        r['all']='all'
    result=[]
    for policy in ('decision','robust'):
        for name in [
            "all",
            "project",
            "cwe",
            "length",
            "graph",
            "loss",
            "flow",
            "truncated",
            "pruned",
            "token_loss",
            *list(rows[0])[list(rows[0]).index("pointer") : list(rows[0]).index("length")],
        ]:
            for k in sorted(set(r[name] for r in rows)):
                a=[r for r in rows if r[name]==k]
                c=Counter((r['label'],r[policy]) for r in a)
                tp,fn,fp,tn=c[1,1],c[1,0],c[0,1],c[0,0]
                result.append(dict(policy=policy,axis=name,group=k,n=len(a),tp=tp,fn=fn,fp=fp,tn=tn,
                    recall=tp/(tp+fn) if tp+fn else '',fpr=fp/(fp+tn) if fp+tn else ''))
    save('groups',result)
    print(result[0])

if __name__=='__main__':
    breakdown(audit())
