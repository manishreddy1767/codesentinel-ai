"""One-pass training-only sampling and pooling controls on original v2 development features."""
import ctypes
import gc
import hashlib
import json
import os
import sqlite3
import time

from .prepare import DEV, OUT, ROOT, WORK, N, V, read, sha, write

os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',
    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_curve
from transformers import AutoTokenizer

from backend.ml.embeddings.embedding_cache import _checksum, _decode, _graph_hash
from backend.ml.graphs.pyg import to_pyg_data
from backend.ml.graphs.shards import ShardedGraphDataset
from backend.ml.graphs.vocabulary import NodeTypeVocabulary
from backend.ml.models.gnn_config import GNNConfig
from backend.ml.models.graph_pooling import build_graph_pool
from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
from backend.ml.models.hybrid_classifier import HybridClassifier
from backend.ml.models.hybrid_dataset import make_hybrid_collate_fn
from backend.ml.models.rgcn_classifier import RGCNClassifier
from backend.ml.training.trainer import Trainer
from backend.ml.utils.seed import set_seed

ARMS=['mean','attention','normalized','stratified','hard']
class Normalized(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mean=build_graph_pool(GNNConfig())
    def forward(self,x,index):
        a=self.mean(x,index=index).float()
        return torch.nn.functional.layer_norm(a,(a.size(-1),))

class Store:
    def __init__(self,s):
        assert s in ('train','valid')
        self.s=s
        self.path=DEV/(s+'.sqlite3')
        self.index=np.load(DEV/(s+'.index.npy'),allow_pickle=False)
        self.graphs=ShardedGraphDataset(ROOT/'cpg'/s,split=s)
        self.tokens=GraphCodeBERTDataset(DEV/'graphcodebert'/f'primevul_{s}_chunked.jsonl',split=s)
        self.vocab=NodeTypeVocabulary.load(ROOT/'features/node_types.json')
        self.width={}
        self.db=sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True,check_same_thread=False)
    def get(self,i):
        rec=self.graphs[i]
        key, cs, blob = self.db.execute(
            "SELECT key,e.checksum,payload FROM tokens t JOIN node_embeddings e ON t.key=e.fingerprint WHERE i=?", (i,)
        ).fetchone()
        meta=json.loads(key)
        assert meta['function_id']==rec.function_id==self.index[i,0] and meta['split']==self.s
        assert meta['graph']==_graph_hash(rec) and _checksum(key,blob)==cs
        em=_decode(blob,tuple(n.id for n in rec.graph.nodes),768)
        return self.tokens[i],to_pyg_data(rec,em,self.vocab,add_reverse=True,semantic_dim=768)
    def width_of(self,i):
        if i not in self.width:
            self.width[i]=max(len(c.input_ids)+len(c.node_ids) for c in self.tokens[i]['chunks'])
        return self.width[i]

class Selection:
    def __init__(self,store,rows):
        self.store=store
        self.indices=rows
        self.ids=store.index[rows,0].tolist()
        self.targets=store.index[rows,4].tolist()
        self.widths=[store.width_of(i) for i in rows]
        assert len(set(self.ids))==len(rows)
    def graph_size(self,i):
        _,_,n,e,_=self.store.index[self.indices[i]]
        return int(n),2*int(e)
    def sequence_width(self,i):return self.widths[i]
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):return self.store.get(self.indices[i])

def mine(t,store,plan):
    start=time.monotonic()
    pool=Selection(store,plan['candidates'])
    assert sum(pool.targets)==0 and not set(pool.ids)&set(t.train_dataset.ids)
    scores,labels=t.evaluate(pool,name='mining')
    assert not labels.any() and np.isfinite(scores).all()
    order=[pool.indices[i] for b in t._graph_sampler(pool,4) for i in b]
    assert sorted(order)==pool.indices
    values=dict(zip(order,scores,strict=True))
    groups=[int(r['group']) for r in read('train.csv')]
    picked=[]
    for g,k in enumerate(plan['quota']):
        eligible=[i for i in order if groups[i]==g]
        assert len(eligible)==2*k
        picked.extend(sorted(eligible,key=lambda i:(-float(values[i]),i))[:k])
    chosen=set(picked)
    write(
        "mining.csv",
        [
            dict(index=i, id=store.index[i, 0], group=groups[i], score=float(values[i]), selected=int(i in chosen))
            for i in sorted(order)
        ],
    )
    return time.monotonic()-start

def run(arm,indices,store,valid,collate,plan,*,seed=42,gamma=0,weight_scale=1.):
    os.environ.update(CODESENTINEL_PREFETCH_ONE='1',CODESENTINEL_SAVE_VALID_PREDICTIONS='1')
    begin=time.monotonic()
    train=Selection(store,indices)
    assert len(train)==N and sum(train.targets)==59 and len(valid)==V and sum(valid.targets)==125
    assert not set(train.ids)&set(valid.ids)
    set_seed(seed)
    g=RGCNClassifier(GNNConfig())
    enc=HierarchicalGraphCodeBERTClassifier(local_files_only=True,dropout=.2,gradient_checkpointing=True,chunk_micro_batch=4)
    model=HybridClassifier(enc,g,.2)
    initial=hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    if arm=='attention':
        with torch.random.fork_rng(devices=[]):
            g.pool=build_graph_pool(GNNConfig(pooling='attention'))
    if arm == "normalized":
        g.pool = Normalized()
    torch.cuda.reset_peak_memory_stats()
    t=Trainer(model,train,valid,collate,torch.device('cuda'),pos_weight=weight_scale*(N-59)/59,
        epochs=1,batch_size=4,eval_batch_size=4,learning_rate=1e-5,weight_decay=.01,warmup_ratio=.06,
        max_grad_norm=10.,grad_accum_steps=8,use_amp=True,amp_dtype='bf16',num_workers=0,
        checkpoint_dir=WORK/arm,checkpoint_every=0,log_every=128,gpu_log_every=0,
        high_loss_threshold=0,monitor='recall_at_fpr_5pct',bucket_lengths=True,graph_budget=(4096,16384),
        pin_memory=False,seed=seed,loss='focal' if gamma else 'bce',focal_gamma=gamma)
    batches=list(t.train_sampler)
    assert sorted(i for b in batches for i in b)==list(range(N)) and len(batches)==512
    order=hashlib.sha256(json.dumps([[train.ids[i] for i in b] for b in batches]).encode()).hexdigest()
    updates=[]
    t.optimizer.register_step_post_hook(lambda *_:updates.append(1))
    set_seed(seed)
    torch.cuda.synchronize()
    start=time.monotonic()
    print(arm,'training',flush=True)
    stats=t.train_epoch(0)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    assert len(updates)==t.global_step==t.scheduler.last_epoch==stats['optimizer_updates']==64
    assert not any(stats[k] for k in ['oom_retries','skipped_batches','amp_skips'])
    assert np.isfinite(stats['max_unclipped_norm']) and all(p.isfinite().all() for p in model.parameters())
    print(arm,'validating',elapsed,flush=True)
    start=time.monotonic()
    scores,y=t.evaluate(valid)
    torch.cuda.synchronize()
    validation=time.monotonic()-start
    assert np.isfinite(scores).all() and len(t._validation_rows)==V
    write(arm+'.csv',[dict(id=i,label=y0,logit=z,score=p) for i,(y0,z,p) in sorted(t._validation_rows.items())])
    f,r,c=roc_curve(y,scores,drop_intermediate=False)
    j=np.argmax(np.where(f<=.05,r,-1))
    result=dict(arm=arm,seed=seed,gamma=gamma,weight_scale=weight_scale,
        grad=stats['gradient_diagnostics']['pre_clip_norm'],max_norm=stats['max_unclipped_norm'],
        initial=initial.hexdigest(),batch_order=order,updates=len(updates),
        train_seconds=elapsed,validation_seconds=validation,train_loss=stats['loss'],validation_bce=t.last_eval_bce['bce'],
        peak_mib=torch.cuda.max_memory_allocated()/2**20,clipped=stats['gradient_diagnostics']['pre_clip_norm']['clipped'],
        recall=float(r[j]),fpr=float(f[j]),threshold=float(c[j]),ap=float(average_precision_score(y,scores)),
        mining_seconds=0.,ids=train.ids,cohorts=sha(OUT/'cohorts.json'),predictions=sha(OUT/(arm+'.csv')))
    print(arm,result['recall'],result['ap'],flush=True)
    if arm=='mean':
        print('Mining disjoint training negatives',flush=True)
        result['mining_seconds']=mine(t,store,plan)
    result['total_seconds']=time.monotonic()-begin
    tmp=OUT/(arm+'.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(OUT/(arm+'.json'))

def main():
    assert __debug__ and torch.cuda.is_bf16_supported(including_emulation=False)
    torch.set_num_threads(2)
    plan=json.loads((OUT/'cohorts.json').read_bytes())
    tr=Store('train')
    va=Store('valid')
    valid=Selection(va,plan['valid'])
    tokenizer=AutoTokenizer.from_pretrained('microsoft/graphcodebert-base',local_files_only=True)
    collate=make_hybrid_collate_fn(tokenizer)
    for arm in ARMS:
        path=OUT/(arm+'.json')
        if path.exists():
            saved=json.loads(path.read_bytes())
            assert saved['cohorts']==sha(OUT/'cohorts.json') and saved['predictions']==sha(OUT/(arm+'.csv'))
            continue
        idx=plan['natural']
        if arm == "stratified":
            idx = plan["stratified"]
        if arm == "hard":
            idx = sorted(plan["positive"] + [int(r["index"]) for r in read("mining.csv") if r["selected"] == "1"])
        gc.collect()
        torch.cuda.empty_cache()
        run(arm,idx,tr,valid,collate,plan)
    tr.db.close()
    va.db.close()

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert power(0x80000001)
    try:
        main()
    finally:
        power(0x80000000)
