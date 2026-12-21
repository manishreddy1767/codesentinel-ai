"""Bounded development-only Hybrid R-GCN comparisons."""
import contextlib
import csv
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

from backend.ml.training.rtx4050 import arguments, profile

os.environ.update((settings := profile("hybrid-rgcn"))[1])
import torch

from backend.ml.training import train
from backend.ml.training.losses import build_criterion
from backend.ml.training.metrics import compute_metrics

opts, env = settings
root = Path('artifacts/pilots/optimization42').resolve()
pilot = root.parent / "stability42"
data = pilot / "data"
ratio = 1992/56
sqrt = math.sqrt(ratio)

grid = [(name, 1e-5, 1. if name=='balanced' else ratio, 10, 32)
        for name in ('weighted','focal','balanced','hard')]


class Balanced:
    def __init__(self, labels):
        rng=random.Random(42)
        pos=[i for i,y in enumerate(labels) if y]
        neg=[i for i,y in enumerate(labels) if not y]
        rng.shuffle(neg)
        draws=[]
        while len(draws)<1024:
            draws.extend(rng.sample(pos,len(pos)))
        self.batches=[]
        for i in range(0,1024,2):
            b=draws[i:i+2]+neg[i:i+2]
            rng.shuffle(b)
            self.batches.append(b)
    def set_epoch(self, epoch):
        assert epoch==0
    def __iter__(self):
        return iter(self.batches)
    def __len__(self):
        return len(self.batches)


class Hard:
    """Retain positives and hardest half of negatives in each microbatch."""
    def __init__(self, criterion):
        self.base=criterion
    def __call__(self, logits, y):
        losses=self.base(logits,y)
        neg=(y==0).float()
        count=neg.sum()
        keep=(count+1).floor().div(2).floor().clamp(min=1)
        order=torch.argsort(logits.detach().float().masked_fill(y>0,-torch.inf),
                            descending=True,stable=True)
        ranks=torch.argsort(order)
        return losses*(y+neg*(ranks<keep)*count/keep)

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)

def run(name, lr, weight, clip, batch):
    start = time.monotonic()
    options = dict(opts, epochs=1, lr=lr, monitor="recall_at_fpr_5pct")
    options.update({"graph-dir":str(data/"graphs"), "chunked-dir":str(data/"graphcodebert"),
        "checkpoint-dir":str(root/name), "checkpoint-every":0, "grad-accum":batch//4,
        "pos-weight":weight, "log-every":128, "gpu-log-every":0, "high-loss-threshold":0})
    print("Starting",name,lr,weight,clip,batch,flush=True)
    with (patch.object(sys,"argv",["train",*arguments(options)]),
          patch.object(train.Trainer,"fit",lambda self:self),
          (root/"setup.log").open("a") as log, contextlib.redirect_stdout(log)):
        t=train.main()
    t.max_grad_norm=clip
    if name=='focal':
        t.criterion=build_criterion("focal",weight,t.device,2.)
    elif name=='balanced':
        t.train_sampler=Balanced(t.train_dataset.targets)
    elif name=='hard':
        t.criterion=Hard(t.criterion)
    batches=list(t.train_sampler)
    assert len(batches)==512 and all(len(b)==4 for b in batches)
    if name!='balanced':
        assert sorted(i for b in batches for i in b)==list(range(2048))
    save(root/name/"batches.json",batches)
    torch.cuda.reset_peak_memory_stats()
    assert t.use_amp and t.amp_dtype==torch.bfloat16 and not t.scaler.is_enabled()
    assert t.device.type=="cuda" and t.bucket_lengths and t.batch_size==4
    assert t.model.chunk_micro_batch==4 and t.grad_accum_steps==batch//4
    assert t.epochs==1 and t.steps_per_epoch==512 and t.total_optimizer_steps==2048//batch
    assert t.pos_weight_value==weight and not t.pin_memory and not t.num_workers
    assert t.seed==42 and t.global_step==0
    for split,d in (("train",t.train_dataset),("valid",t.valid_dataset)):
        assert list(zip(d.ids,d.targets, strict=False))==cohorts[split]
    actual=[]
    seen=set()
    def observe(model,inputs,out):
        seen.add((torch.is_autocast_enabled("cuda"),out.dtype))
    t.model.register_forward_hook(observe)
    t.optimizer.register_step_post_hook(lambda *_:actual.append(1))
    train_stats=t.train_epoch(0)
    assert len(actual)==t.global_step==t.scheduler.last_epoch==train_stats["optimizer_updates"]==2048//batch
    assert not any(train_stats[k] for k in ("oom_retries","skipped_batches","amp_skips"))
    diag=train_stats["gradient_diagnostics"]
    assert [diag["by_class"][s]["examples"] for s in ("negative", "positive")] == (
        [1024, 1024] if name == "balanced" else [1992, 56]
    )
    assert math.isfinite(train_stats["max_unclipped_norm"])
    assert all(torch.isfinite(p).all() for p in t.model.parameters())
    print(name,"validating",len(actual),"updates",flush=True)
    scores,y=t.evaluate(t.valid_dataset)
    assert seen=={(True,torch.bfloat16)}
    metrics=compute_metrics(scores,y)
    assert len(scores)==4096 and y.sum()==123
    from sklearn.metrics import roc_curve
    fpr,tpr,thresholds=roc_curve(y,scores,drop_intermediate=False)
    idx=max((i for i,f in enumerate(fpr) if f<=.05), key=lambda i:tpr[i])
    threshold=float(thresholds[idx])
    m=compute_metrics(scores,y,threshold)
    assert m.recall==metrics.recall_at_fpr_5pct and m.fp<=198
    ordered=[cohorts["valid"][i] for b in t._graph_sampler(t.valid_dataset,4) for i in b]
    assert [v for _,v in ordered]==y.tolist()
    norms=diag["pre_clip_norm"]
    row=dict(name=name,lr=lr,pos_weight=weight,clip=clip,effective_batch=batch,updates=len(actual),
             valid_recall_5=m.recall,pr_auc=m.pr_auc,tp=m.tp,fp=m.fp,threshold=threshold,
             valid_bce=t.last_eval_bce["bce"],train_loss=train_stats["loss"],
             clipped=norms["clipped"],p50=norms["p50"],p95=norms["p95"],maximum=norms["max"],
             peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start)
    with (root/name/"valid.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["function_id","label","score"])
        writer.writerows((key,label,float(p)) for (key,label),p in zip(ordered,scores,strict=True))
    save(root/name/"result.json",dict(summary=row,train=train_stats,validation=m.to_dict(),
        validation_losses=t.last_eval_bce,hashes=hashes,seed=42,precision="BF16",options=options))
    print("DONE",name,m.tp,m.fp,m.recall,m.pr_auc,norms["clipped"],row["peak_mib"],flush=True)

if __name__=="__main__":
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    hashes=json.loads((pilot/"hybrid-rgcn/config.json").read_bytes())["data"]
    cohorts={}
    for split in ("train","valid"):
        raw=(data/f"{split}.ids.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[split]
        cohorts[split]=[(r["function_id"],r["target"]) for r in map(json.loads,raw.splitlines())]
    assert [len(set(k for k,y in v)) for v in cohorts.values()]==[2048,4096]
    assert set(dict(cohorts["train"])).isdisjoint(dict(cohorts["valid"]))
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert power(0x80000001)
    try:
        rows=[]
        for args in grid:
            gc.collect()
            torch.cuda.empty_cache()
            result=root/args[0]/"result.json"
            if not result.exists():
                run(*args)
            row=json.loads(result.read_bytes())["summary"]
            assert tuple(row[k] for k in ("name","lr","pos_weight","clip","effective_batch"))==args
            rows.append(row)
            with (root/"summary.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    finally:
        power(0x80000000)
