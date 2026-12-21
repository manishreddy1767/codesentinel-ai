"""Observe one live Windows launcher and its v2 checkpoints without modifying them."""
import ctypes
import json
import math
import sys
import time
from pathlib import Path

root=Path('artifacts/checkpoints/primevul_v2/hybrid-rgcn/seed42-g2-w100')

def inspect_state(path):
    import torch
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    extra=state['extra']
    assert extra['monitor']=='recall_at_fpr_5pct'
    partial=extra['partial_epoch']
    norms=[float(w[0]) for w in partial.get('windows',[])]
    assert all(map(math.isfinite,norms))
    history=extra['history']
    fields=('epoch','train_loss','valid_recall','valid_recall_at_fpr_5pct','valid_pr_auc',
            'optimizer_updates','max_unclipped_norm','clipped_updates','amp_skips','peak_cuda_mib')
    metrics=[{k:r[k] for k in fields} for r in history]
    return dict(step=state['global_step'],completed_epochs=state['epoch'],batch=state['batch_in_epoch'],
                skips=extra['amp_skips'],max_norm=max(norms,default=None),clipped=sum(n>10 for n in norms),
                windows=len(norms),loss=partial.get('loss_sum',0)/max(1,partial.get('functions',0)),
                best_epoch=extra['best_epoch'],metrics=metrics)

def main():
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x100000,False,int(sys.argv[1]))
    if not handle:
        raise OSError("Launcher unavailable")
    proc=ctypes.c_void_p(handle)
    try:
        path=root/'latest_checkpoint.pt'
        stamp=None
        while True:
            if not kernel.SetThreadExecutionState(0x80000003):
                raise OSError("Power request failed")
            if path.exists() and path.stat().st_mtime_ns!=stamp:
                try:
                    current=path.stat().st_mtime_ns
                    print(json.dumps(inspect_state(path),allow_nan=False),flush=True)
                    stamp=current
                except Exception as exc:
                    print(time.ctime(),repr(exc),file=sys.stderr,flush=True)
            status=kernel.WaitForSingleObject(proc,30000)
            if status == 0:
                break
            if status != 258:
                raise OSError("Cannot observe launcher")
        trace=(root/'training.log').read_text(encoding='utf8')
        print(json.dumps(dict(restored='best checkpoint restored' in trace,
                              best_file=(root/'best_codebert.pt').exists())),flush=True)
    finally:
        kernel.CloseHandle(proc)
        print('Power request released:',bool(kernel.SetThreadExecutionState(0x80000000)),flush=True)

if __name__=='__main__':
    main()
