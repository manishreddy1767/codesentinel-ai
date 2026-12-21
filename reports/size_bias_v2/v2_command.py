"""Preview by default. Only --run starts a new v2 training job."""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from backend.ml.training.rtx4050 import arguments


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--gamma',type=int,choices=(0,1,2),required=True)
    parser.add_argument('--weight-percent',type=int,choices=(50,100),required=True)
    args=parser.parse_args()
    from backend.ml.training.freeze import require_training_allowed
    if args.run:
        require_training_allowed()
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
    if dest.resolve().parent != Path('artifacts/checkpoints/primevul_v2/hybrid-rgcn').absolute():
        raise ValueError('Unexpected checkpoint location')
    saved = dict(
        environment={
            k: env[k]
            for k in set(profile["environment"]) | {"CODESENTINEL_PREFETCH_ONE", "CODESENTINEL_SAVE_VALID_PREDICTIONS"}
        },
        options=opts,
    )
    if args.resume:
        if not (dest/'latest_checkpoint.pt').is_file() or json.loads((dest/'profile.json').read_bytes())!=saved:
            raise ValueError('Missing resume state or mismatched profile')
    cli=arguments(opts)+(['--resume'] if args.resume else [])
    cmd=[sys.executable,'-B','-u','-m','backend.ml.training.train',*cli]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not args.run:
        from backend.ml.training.train import parse_training_args
        parsed=parse_training_args(cli)
        assert parsed.checkpoint_dir==dest and parsed.resume==args.resume
        return
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(0x80000003):
        raise OSError('Cannot acquire sleep hold')
    try:
        import msvcrt

        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import torch,sys; sys.exit(0 if torch.cuda.is_available() and "
                "torch.cuda.is_bf16_supported(including_emulation=False) else 1)",
            ],
            env=env,
            check=True,
        )
        if shutil.disk_usage('.').free < 6*1024**3:
            raise RuntimeError('Insufficient checkpoint space')
        dest.mkdir(parents=True,exist_ok=args.resume)
        with (dest/'run.lock').open('a+b') as lock, (dest/'training.log').open('a',encoding='utf8') as log:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if not args.resume:
                (dest/'profile.json').write_text(json.dumps(saved,indent=2))
            env['PYTHONIOENCODING']='utf-8'
            print(time.ctime(),'sleep hold active',cmd,file=log,flush=True)
            with subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT) as job:
                print('Training PID',job.pid,flush=True)
                with (dest/'gpu.csv').open('a',encoding='utf8') as gpu:
                    while job.poll() is None:
                        try:
                            subprocess.run(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],stdout=gpu,timeout=15)
                        except (OSError,subprocess.TimeoutExpired) as exc:
                            print(exc,flush=True)
                        try:
                            job.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                if job.returncode:
                    raise RuntimeError(f'Training exited {job.returncode}, see {log.name}')
            with (dest/'training.log').open('rb') as trace:
                trace.seek(max(0,trace.seek(0,2)-4096))
                if b'restored to best epoch' not in trace.read() or not (dest/'best_codebert.pt').is_file():
                    raise RuntimeError('Best checkpoint restoration unconfirmed')
            print(time.ctime(),'best checkpoint restored',file=log,flush=True)
    finally:
        if not power(0x80000000):
            raise OSError('Sleep hold release failed')
        print('Sleep hold released',flush=True)


if __name__=='__main__':
    main()
