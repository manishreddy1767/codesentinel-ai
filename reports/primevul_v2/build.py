"""Run from repository root with python -B -m reports.primevul_v2.build."""
import csv
import ctypes
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from artifacts.cpg.primevul_project_disjoint import run as original
from backend.ml.graphs.shards import ShardedGraphDataset

ROOT=Path("artifacts/primevul_v2")
STORE=ROOT/"cpg"
OUTPUT=ROOT/"manifests"
FEATURES=ROOT/"features"
V1=Path("artifacts/features/primevul_project_disjoint")
OLD=Path("artifacts/manifests/primevul_project_disjoint/development")
SPLITS=("valid","train")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True),encoding="utf8")
    tmp.replace(path)

def prepare(split,ids,projects):
    assert split in SPLITS
    source=original.source(split)
    sha=digest(source)
    prev=json.loads((original.ROOT/split/"coverage.json").read_bytes())
    assert sha==prev["source_sha256"]
    manifest=OUTPUT/(split+".jsonl")
    oldfile=OLD/(split+".jsonl")
    old={r["function_id"]:r for r in map(json.loads,oldfile.open("rb"))}
    assert len(old)==prev["graphs"]
    counts=Counter()
    parts=set()
    with (
        source.open("rb") as src,
        Path("reports/cpg_audit_v2", split + ".csv").open() as audit,
        manifest.with_suffix(".tmp").open("wb") as dest,
    ):
        for i,(raw,a) in enumerate(zip(src,csv.DictReader(audit),strict=True),1):
            r=json.loads(raw)
            key=r["idx"]
            project=r["project"].strip().casefold()
            assert key not in ids and project and project not in projects
            assert (key,i,r["target"])==tuple(int(a[k]) for k in ("function_id","line","label"))
            assert r.get("split",split)==split
            ids.add(key)
            parts.add(project)
            status=a["status"]
            assert status in {"failed","same","recovered","changed"}
            ref=old.pop(key,None)
            assert bool(ref)==(status in {"same","changed"})
            if ref:
                assert ref["split"] == split and ref["source_line"] == i
            counts[status]+=1
            if status == "failed":
                continue
            item=dict(function_id=key,split=split,source_line=i,graph_index=counts["included"],
                      label=r["target"],project=project,status=status,v1_index=ref["graph_index"] if ref else None,
                      graph_sha256=a["graph_digest"],source_sha256=hashlib.sha256(r["func"].encode()).hexdigest())
            dest.write(json.dumps(item,sort_keys=True,separators=(",",":")).encode()+b"\n")
            counts["included"]+=1
            counts["positive" if r["target"] else "negative"]+=1
    assert not old
    projects.update(parts)
    if manifest.exists():
        assert digest(manifest) == digest(manifest.with_suffix(".tmp"))
    manifest.with_suffix(".tmp").replace(manifest)
    return dict(counts,projects=len(parts),source_sha256=sha,sha256=digest(manifest),old_manifest=digest(oldfile))

def main():
    assert __debug__
    OUTPUT.mkdir(parents=True,exist_ok=True)
    FEATURES.mkdir(exist_ok=True)
    for file in ("node_types.json","relations.json"):
        if not (FEATURES / file).exists():
            shutil.copyfile(V1 / file, FEATURES / file)
        assert digest(FEATURES/file)==digest(V1/file)
    ids,projects=set(),set()
    summary={s:prepare(s,ids,projects) for s in SPLITS}
    put(OUTPUT/"summary.json",summary)
    print(summary,flush=True)
    original.ROOT=STORE
    original.start=time.monotonic()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for s in SPLITS:
            original.run(s,summary[s]["source_sha256"],pool)
            ds=ShardedGraphDataset(STORE/s,split=s)
            assert len(ds)==summary[s]["included"]
            assert sum(1 for _ in (STORE/s/"failures.jsonl").open("rb"))==summary[s]["failed"]
            put(
                STORE / s / "fingerprints.json",
                {p.name: digest(p) for p in sorted((STORE / s).glob("graph-*")) if p.is_file()},
            )
            print(s,"verified count",len(ds),flush=True)

if __name__=="__main__":
    power=ctypes.windll.kernel32.SetThreadExecutionState
    assert power(0x80000001)
    try:
        main()
    finally:
        power(0x80000000)
