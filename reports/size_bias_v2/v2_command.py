"""Preview by default. Only --run starts a new v2 training job."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from backend.ml.training.rtx4050 import arguments


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--gamma',type=int,choices=(0,1,2),required=True)
    parser.add_argument('--weight-percent',type=int,choices=(50,100),required=True)
    args=parser.parse_args()
    old=Path('artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16')
    profile=json.loads((old/'profile.json').read_bytes())
    root=Path('artifacts/primevul_v2')
    dev=root/'features/development'
    dest=Path('artifacts/checkpoints/primevul_v2/hybrid-rgcn')/f'seed42-g{args.gamma}-w{args.weight_percent}'
    opts=profile['options'].copy()
    opts.update({'checkpoint-dir':str(dest),'chunked-dir':str(dev/'graphcodebert'),
                 'graph-dir':str(root/'cpg'),'embedding-cache':str(dev),
                 'vocabulary':str(root/'features/node_types.json'),
                 'loss':'focal' if args.gamma else 'bce','focal-gamma':args.gamma,
                 'pos-weight':(158005-4515)/4515*args.weight_percent/100})
    assert opts['lr']==1e-5 and opts['epochs']==10 and opts['architecture']=='hybrid'
    assert opts['monitor']=='recall_at_fpr_5pct' and opts['patience']==3 and opts['seed']==42
    assert Path(opts['vocabulary']).is_file()
    for split in ['train','valid']:
        assert (dev/(split+'.sqlite3')).is_file() and (root/'cpg'/split).is_dir()
        assert (dev/'graphcodebert'/f'primevul_{split}_chunked.jsonl').is_file()
    env=dict(os.environ,**profile['environment'])
    env.update(CODESENTINEL_PREFETCH_ONE='1',CODESENTINEL_SAVE_VALID_PREDICTIONS='1')
    cmd=[sys.executable,'-B','-u','-m','backend.ml.training.train',*arguments(opts)]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not args.run:
        from backend.ml.training.train import parse_training_args
        parsed=parse_training_args(arguments(opts))
        assert parsed.checkpoint_dir==dest and not parsed.resume
        return
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(0x80000001):
        raise OSError('Cannot acquire sleep hold')
    try:
        dest.mkdir(parents=True,exist_ok=False)
        (dest/'profile.json').write_text(json.dumps(dict(environment={k:env[k] for k in set(profile['environment'])|{'CODESENTINEL_PREFETCH_ONE','CODESENTINEL_SAVE_VALID_PREDICTIONS'}},options=opts),indent=2))
        subprocess.run(cmd,env=env,check=True)
    finally:
        power(0x80000000)


if __name__=='__main__':
    main()
