"""Cross-check sealed development artifacts, model metrics, and physical storage."""
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from .build import FEATURES, OUTPUT, ROOT, SPLITS, STORE, digest, original, put

OUT=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open(encoding='utf8') as f:
        yield from csv.DictReader(f)

def finish():
    seen=set()
    projects=set()
    summary={}
    total=Counter()
    for s in SPLITS:
        audit=read(OUT/(s+'.audit.json'))
        account=audit['account']
        feat=audit['features']
        assert account==read(OUTPUT/'summary.json')[s]
        assert digest(OUTPUT/(s+'.jsonl'))==account['sha256']
        assert digest(original.source(s))==account['source_sha256']
        ids=set()
        names=set()
        counts=Counter()
        with (OUTPUT/(s+'.jsonl')).open('rb') as f:
            for i,item in enumerate(map(json.loads,f)):
                assert item['split']==s and i==item['graph_index']
                assert item['function_id'] not in ids
                ids.add(item['function_id'])
                names.add(item['project'])
                counts[item['status']]+=1
                counts['positive' if item['label'] else 'negative']+=1
        assert all(account[k]==v for k,v in counts.items())
        failed=Counter()
        bad=set()
        with (STORE/s/'failures.jsonl').open('rb') as log:
            for row in map(json.loads,log):
                assert row['split']==s and row['function_id'] not in ids and row['function_id'] not in bad
                bad.add(row['function_id'])
                names.add(row['project'].strip().casefold())
                failed[row['label']]+=1
        assert len(bad)==account['failed']
        assert not (ids|bad)&seen and not names&projects
        seen.update(ids|bad)
        projects.update(names)
        source=read(Path('artifacts/cpg/primevul_project_disjoint')/s/'coverage.json')
        assert account['positive']+failed[1]==source['vulnerable']['total']
        assert account['negative']+failed[0]==source['benign']['total']
        assert feat['generated']==account['recovered']+account['changed']
        for field in (
            "generated",
            "reused",
            "generated_token_bytes",
            "generated_embedding_bytes",
            "reused_token_bytes",
            "reused_embedding_bytes",
            "nodes",
            "matched",
            "guided_truncated",
            "bytes",
        ):
            total[field]+=feat[field]
        summary[s]=dict(account,failed_positive=failed[1],failed_negative=failed[0],
                        batch_hashes=audit['plans'],cache_sha256=feat['database_sha256'])
    assert total['reused']==144313 and total['generated']==29259 and len(seen)==203230
    ref=read(Path('reports/ensemble_validation/sha256.json'))
    for name,key in [('gatv2','gatv2_checkpoint'),('hybrid-rgcn','hybrid_checkpoint')]:
        ck=Path('artifacts/checkpoints/rtx4050')/name/'seed42/bf16/best_codebert.pt'
        model=read(OUT/(name+'.json'))
        assert digest(ck)==model['checkpoint']==ref[key]
        assert model['predictions']==digest(OUT/(name+'.csv'))
        assert model['manifest']==summary['valid']['sha256']
        summary[name]=model
    fixed={(r['model'],r['cohort'],r['cap']):r for r in rows(OUT/'metrics.csv') if r['rule']=='frozen'}
    for name in ('Hybrid R-GCN','GATv2'):
        for cap in ('1','5','10','20'):
            def get(c, name=name, cap=cap):
                return fixed[name,c,cap]
            for field in ('tp','fp','tn','fn','positive','n'):
                assert int(get('matched')[field])+int(get('recovered')[field])==int(get('expanded')[field])
                assert int(get('same')[field])+int(get('changed')[field])==int(get('matched')[field])
            assert float(get('expanded')['source_recall'])==int(get('expanded')['tp'])/717
            print(name,cap,[(c,get(c)['tp'],get(c)['fp']) for c in ('v1','matched','expanded')])
    def size(p):return sum(q.stat().st_size for q in p.rglob('*') if q.is_file())
    physical={p.name:size(p) for p in (STORE,OUTPUT,FEATURES)}
    summary.update(storage_bytes=physical,all_bytes=sum(physical.values()),totals=dict(total),
                   free_bytes=shutil.disk_usage(ROOT).free,format_version=2)
    put(OUT/'inventory.json',summary)
    print(total,physical)
if __name__=='__main__':
    assert __debug__
    finish()
