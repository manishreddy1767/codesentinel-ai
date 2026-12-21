"""Bounded v2 loss screen. Prior mean and production checkpoints are read-only."""
import gc
import json

from . import pilot as p

GRID=((0,1.),(2,1.),(1,1.),(1,.5),(2,.5))

def name(seed,g,w):
    return f'loss_{seed}_{g}_{int(100*w)}'

def main():
    assert __debug__ and p.torch.cuda.is_bf16_supported(including_emulation=False)
    p.torch.set_num_threads(2)
    plan=json.loads((p.OUT/'cohorts.json').read_bytes())
    tr=p.Store('train')
    va=p.Store('valid')
    valid=p.Selection(va,plan['valid'])
    collate=p.make_hybrid_collate_fn(p.AutoTokenizer.from_pretrained('microsoft/graphcodebert-base',local_files_only=True))
    for seed in (42,43,44):
        results=[]
        for g,w in GRID:
            arm=name(seed,g,w)
            path=p.OUT/(arm+'.json')
            if not path.exists():
                gc.collect()
                p.torch.cuda.empty_cache()
                p.run(arm,plan['natural'],tr,valid,collate,plan,seed=seed,gamma=g,weight_scale=w)
            row=json.loads(path.read_bytes())
            assert row['cohorts']==p.sha(p.OUT/'cohorts.json') and row['predictions']==p.sha(p.OUT/(arm+'.csv'))
            assert (row['seed'],row['gamma'],row['weight_scale'])==(seed,g,w)
            results.append(row)
            assert all(row[k]==results[0][k] for k in ('ids','initial','batch_order'))
        print('verified',seed,flush=True)
    tr.db.close()
    va.db.close()

if __name__=='__main__':
    power=p.ctypes.windll.kernel32.SetThreadExecutionState
    assert power(0x80000001)
    try:
        main()
    finally:
        power(0x80000000)
