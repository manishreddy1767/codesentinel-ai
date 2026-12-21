"""Intervene on the frozen production classifier on the common validation subset."""
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from backend.ml.evaluation.evaluator import load_model_from_checkpoint

from .audit import arrays, best, metric
from .pilot import OUT, AutoTokenizer, Store, ctypes, make_hybrid_collate_fn, set_seed, torch
from .prepare import read, sha, write


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    set_seed(42)
    ck=Path('artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16/best_codebert.pt')
    assert sha(ck)==json.loads((OUT.parent/'primevul_v2/hybrid-rgcn.json').read_bytes())['checkpoint']
    model,saved=load_model_from_checkpoint(ck,torch.device('cuda'),chunk_micro_batch=4,local_files_only=True)
    model.eval()
    assert model.transformer.function_pooling=='mean'
    del saved
    data=Store('valid')
    subset=json.loads((OUT/'cohorts.json').read_bytes())['valid']
    x=arrays(read('valid.csv'))
    subset.sort(key=data.width_of)
    tokenizer=AutoTokenizer.from_pretrained('microsoft/graphcodebert-base',local_files_only=True)
    collate=make_hybrid_collate_fn(tokenizer)
    outputs=[]
    start=time.monotonic()
    for offset in range(0,len(subset),4):
        idx=subset[offset:offset+4]
        b=collate([data.get(i) for i in idx])
        g=b['graphs'].to('cuda')
        w=model.classifier.weight[0].float()
        bias=model.classifier.bias.float()[0]
        owner=b['function_index'].to('cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            text = model.transformer._encode_graph_chunks(
                *[b[k].to("cuda") for k in ("input_ids", "position_idx", "attention_mask")]
            )
            pooled=model.transformer._aggregate(text,owner,len(idx))
            graph=model.gnn.encode_graphs(g)
            orig=model.classifier(torch.cat([pooled,graph],1)).flatten().float()
            variants={}
            original=g.x
            for key,columns in [('no_span',[-1]),('no_degrees',[-2,-3]),('no_depth',[-4]),
                                ('no_structure',slice(-5,None)),('no_semantic',slice(None,-5))]:
                g.x=original.clone()
                g.x[:,columns]=0
                variants[key]=model.gnn.encode_graphs(g)
            g.x=original
        a=pooled.float()@w[:-128]
        c=graph.float()@w[-128:]
        z=a+c+bias
        norm=graph.float().norm(dim=1)
        current=dict(logit=z,production=orig,text_contribution=a,graph_contribution=c,graph_norm=norm,
                     first_chunk=text[b['num_chunks'].cumsum(0)-b['num_chunks']].float()@w[:-128]+c+bias)
        current.update({key:a+vec.float()@w[-128:]+bias for key,vec in variants.items()})
        current['unit_norm_scaled']=a+torch.nn.functional.normalize(graph.float(),dim=1)@w[-128:]*(128**.5)+bias
        for j,i in enumerate(idx):
            outputs.append(dict(id=int(x['id'][i]),label=int(x['label'][i]),nodes=int(x['nodes'][i]),
                                chunks=int(b['num_chunks'][j]),**{k:float(v[j]) for k,v in current.items()}))
        if offset % 1024 == 0:
            print("probe", offset, round(time.monotonic() - start), flush=True)
    data.db.close()
    assert sha(ck)==json.loads((OUT.parent/'primevul_v2/hybrid-rgcn.json').read_bytes())['checkpoint']
    assert len(set(r['id'] for r in outputs))==len(subset)
    write('probe_scores.csv',outputs)
    def arr(k):
        return np.array([r[k] for r in outputs])
    y=arr('label')
    n=arr('nodes')
    z=arr('logit')
    print('max recombination error',np.max(abs(z-arr('production'))))
    assert np.max(abs(z-arr('production')))<.1
    rows=[]
    for k in current:
        s=arr(k)
        assert np.isfinite(s).all()
        cut=best(y,s)
        rows.append(
            dict(
                variant=k,
                negative_rho=spearmanr(n[y == 0], s[y == 0]).statistic,
                positive_rho=spearmanr(n[y == 1], s[y == 1]).statistic,
                sd=s.std(),
                median_abs_change=np.median(abs(z - s))
                if k not in ("text_contribution", "graph_contribution", "graph_norm")
                else "",
                negative_gap=s[(y == 0) & (n > 512)].mean() - s[(y == 0) & (n <= 512)].mean(),
                **metric(y, s, s >= cut),
            )
        )
    write('probe.csv',rows)
if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert __debug__ and power(0x80000001)
    try:
        main()
    finally:
        power(0x80000000)
