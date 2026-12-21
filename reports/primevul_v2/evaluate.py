"""Read-only development checkpoint scoring on v2 validation only."""
import os

os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import csv
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from transformers import AutoTokenizer

from backend.ml.embeddings.embedding_cache import _checksum, _decode, _graph_hash
from backend.ml.evaluation.evaluator import load_model_from_checkpoint
from backend.ml.graphs.pyg import to_pyg_data
from backend.ml.graphs.shards import ShardedGraphDataset
from backend.ml.graphs.vocabulary import NodeTypeVocabulary
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
from backend.ml.models.hybrid_dataset import collate_hybrid
from backend.ml.training.graph_training import collate_graphs
from backend.ml.utils.seed import set_seed

from .build import FEATURES, OUTPUT, STORE, digest, put
from .verify import DEST, DEV, Sizes, immutable, plan, read

OLD=Path('reports/Hybrid_RGCN_vs_GATv2')
MODELS={'gatv2':('GATv2','gatv2','gatv2_checkpoint'),'hybrid-rgcn':('Hybrid R-GCN','hybrid','hybrid_checkpoint')}

def load_csv(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def write(name,rows):
    path=DEST/(name+'.csv')
    with path.with_suffix('.part').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.part').replace(path)

@torch.inference_mode()
def score(name,items):
    hybrid=name=='hybrid-rgcn'
    device=torch.device('cuda')
    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    folder=Path('artifacts/checkpoints/rtx4050')/name/'seed42/bf16'
    ck=folder/'best_codebert.pt'
    ckhash=read(Path('reports/ensemble_validation/sha256.json'))[MODELS[name][2]]
    assert digest(ck)==ckhash
    model,saved=load_model_from_checkpoint(ck,device,chunk_micro_batch=4 if hybrid else None,local_files_only=True)
    assert saved['extra']['best_epoch']==(1 if hybrid else 2)
    model.eval()
    del saved
    start=time.monotonic()
    vocab=NodeTypeVocabulary.load(FEATURES/'node_types.json')
    ds=ShardedGraphDataset(STORE/'valid',split='valid')
    idx=np.load(DEV/'valid.index.npy',allow_pickle=False)
    if hybrid:
        tokenizer=AutoTokenizer.from_pretrained('microsoft/graphcodebert-base',local_files_only=True)
        tokens=GraphCodeBERTDataset(DEV/'graphcodebert/primevul_valid_chunked.jsonl',tokenizer,split='valid')
        widths=[tokens.sequence_width(i) for i in range(len(ds))]
    else:
        widths = [0] * len(ds)
    batches,signature=plan(Sizes(idx,widths),'valid',name)
    assert signature==read(DEST/'valid.audit.json')['plans'][name]
    results=[None]*len(items)
    with immutable(DEV/'valid.sqlite3') as db:
        for b,indices in enumerate(batches):
            graphs=[]
            for i in indices:
                rec=ds[i]
                item=items[i]
                key, cs, payload = db.execute(
                    "SELECT key,e.checksum,payload FROM tokens t "
                    "JOIN node_embeddings e ON t.key=e.fingerprint WHERE i=?",
                    (i,),
                ).fetchone()
                k=json.loads(key)
                assert rec.function_id==item['function_id']==k['function_id'] and rec.split==k['split']=='valid'
                assert rec.graph.label==item['label'] and item['graph_index']==i
                assert (
                    k["source"] == item["source_sha256"]
                    and k["graph"] == _graph_hash(rec)
                    and _checksum(key, payload) == cs
                )
                emb=_decode(payload,tuple(n.id for n in rec.graph.nodes),768)
                graphs.append(to_pyg_data(rec,emb,vocab,semantic_dim=768,add_reverse=True))
            if hybrid:
                pack=collate_hybrid([(tokens[i],g) for i,g in zip(indices,graphs, strict=False)],tokenizer=tokenizer)
                kwargs = {
                    field: pack[field].to(device)
                    for field in ("input_ids", "position_idx", "attention_mask", "function_index")
                }
            else:
                pack=collate_graphs(graphs)
                kwargs={}
            assert pack['graphs'].function_id==[items[i]['function_id'] for i in indices]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(pack['graphs'].to(device),**kwargs).float()
            assert logits.shape==(len(indices),) and torch.isfinite(logits).all()
            for i,z,p in zip(indices,logits.tolist(),logits.sigmoid().tolist(),strict=True):
                assert results[i] is None
                results[i]=dict(function_id=items[i]['function_id'],split='valid',label=items[i]['label'],
                                status=items[i]['status'],logit=z,probability=p)
            if b % 400 == 0:
                print(name, b, len(batches), round(time.monotonic() - start), flush=True)
    assert digest(ck)==ckhash and all(results)
    write(name,results)
    put(DEST/(name+'.json'),dict(checkpoint=ckhash,predictions=digest(DEST/(name+'.csv')),
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,plan=signature,
        manifest=digest(OUTPUT/'valid.jsonl')))

def summarize(items):
    old={int(r['function_id']):r for r in load_csv(OLD/'paired_predictions.csv')}
    thresholds=load_csv(OLD/'metrics.csv')
    totals=read(Path('artifacts/cpg/primevul_project_disjoint/valid/coverage.json'))
    raw=totals['vulnerable']['total']
    assert raw==717 and set(old)=={r['function_id'] for r in items if r['status']!='recovered'}
    rows=[]
    for name,(model,prefix,_) in MODELS.items():
        pred=load_csv(DEST/(name+'.csv'))
        info=read(DEST/(name+'.json'))
        assert info['predictions']==digest(DEST/(name+'.csv')) and info['manifest']==digest(OUTPUT/'valid.jsonl')
        for p,r in zip(pred,items,strict=True):
            assert (int(p['function_id']),int(p['label']),p['split'])==(r['function_id'],r['label'],'valid')
            if r['function_id'] in old:
                assert int(old[r['function_id']]['label'])==r['label']
        for cohort in ('v1','matched','expanded','recovered','same','changed'):
            ix=[i for i,r in enumerate(items) if cohort=='expanded' or r['status']==cohort or
                (cohort in ('matched','v1') and r['function_id'] in old)]
            y=np.array([items[i]['label'] for i in ix])
            p = np.array(
                [
                    float(
                        old[items[i]["function_id"]][prefix + "_probability"]
                        if cohort == "v1"
                        else pred[i]["probability"]
                    )
                    for i in ix
                ]
            )
            ap=average_precision_score(y,p)
            auc=roc_auc_score(y,p)
            f,t,cuts=roc_curve(y,p,drop_intermediate=False)
            for row in thresholds:
                if row["model"] != model:
                    continue
                cap=int(row['cap_pct'])
                cut=float(row['threshold'])
                for rule,threshold in [('frozen',cut),('empirical',cuts[np.argmax(np.where(f<=cap/100,t,-1))])]:
                    d=p>=threshold
                    tn,fp,fn,tp=map(int,np.bincount(2*y+d,minlength=4))
                    if rule == "empirical":
                        assert fp * 100 <= cap * (fp + tn)
                    if cohort == "v1" and rule == "frozen":
                        assert (tn, fp, fn, tp) == tuple(int(row[k]) for k in ("tn", "fp", "fn", "tp"))
                    rows.append(dict(model=model,cohort=cohort,rule=rule,cap=cap,n=len(y),positive=int(y.sum()),threshold=threshold,
                        fpr=fp/(fp+tn),recall=tp/(tp+fn),precision=tp/max(1,tp+fp),f2=5*tp/(5*tp+4*fn+fp),
                        average_precision=ap,roc_auc=auc,tn=tn,fp=fp,fn=fn,tp=tp,
                        source_recall=tp/raw if cohort in ('matched','expanded','v1') else ''))
    write('metrics',rows)

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert __debug__ and power(0x80000001)
    try:
        torch.set_num_threads(2)
        items=list(map(json.loads,(OUTPUT/'valid.jsonl').open('rb')))
        assert read(DEST/'valid.audit.json')['account']['sha256']==digest(OUTPUT/'valid.jsonl')
        for name in (sys.argv[1:] or MODELS):
            if name == "summary":
                continue
            assert name in MODELS
            score(name,items)
            gc.collect()
            torch.cuda.empty_cache()
        if all((DEST / (n + ".json")).exists() for n in MODELS):
            summarize(items)
    finally:
        power(0x80000000)
