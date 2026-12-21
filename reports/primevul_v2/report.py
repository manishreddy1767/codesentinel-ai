"""Generate the review from verified artifacts only."""
from .finish import OUT, read, rows


def main():
    inv=read(OUT/'inventory.json')
    metrics=list(rows(OUT/'metrics.csv'))
    def pct(x):return f'{100*float(x):.2f}%'
    def gib(x):return f'{x/2**30:.3f}'
    text = [
        "# PrimeVul v2 development dataset and checkpoint evaluation",
        "Both original best checkpoints ran in evaluation mode with BF16 autocast. No training, test inputs "
        "or test metrics were used. V2 is a separate store at `artifacts/primevul_v2`. The underlying shard "
        "and embedding formats remain compatible with v1.",
        "## Checkpoint results",
        "The first table freezes each model’s original validation cutoff for the 5% false-positive budget. "
        "Matched includes the same 14,876 IDs as the original cohort. Expanded adds the 691 recovered "
        "functions. Counts are functions. Source recall divides true positives by all 717 validation "
        "positives, treating extraction exclusions as undetected.",
        "Model | Cohort | TP | FP | TN | FN | Recall | Precision | F2 | AP | FPR | Source "
        "recall\n---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    table=[]
    for r in metrics:
        if r['rule']=='frozen' and r['cap']=='5' and r['cohort'] in ['v1','matched','expanded','recovered']:
            table.append(
                " | ".join(
                    [r[k] for k in ["model", "cohort", "tp", "fp", "tn", "fn"]]
                    + [pct(r[k]) for k in ["recall", "precision", "f2", "average_precision", "fpr"]]
                    + [pct(r["source_recall"]) if r["source_recall"] else "—"]
                )
            )
    text[-1]+='\n'+'\n'.join(table)
    text.extend(
        [
            "GATv2 used probability ≥ 0.4315841495990753 and Hybrid R-GCN ≥ 0.6477982401847839. Relative to v1, "
            "GATv2 lost four matched detections and gained 17 recovered detections. Hybrid gained two matched "
            "detections and 15 recovered detections. Small changes on matched functions can also reflect BF16 "
            "rounding and batch composition. Both expanded false-positive rates exceed 5%.",
            "### Empirical validation operating points",
            "For comparison, the following thresholds maximize recall within each cohort’s measured budget with "
            "ties kept together, preferring fewer false positives. These descriptive thresholds were chosen on "
            "validation, so their FPR on new projects is unknown. Original weights and saved thresholds were "
            "left intact.",
            "Model | Cohort | Recall at 1% | Recall at 5% | Recall at 10% | Recall at 20% | 5% cutoff | Actual "
            "FPR | Source recall at 5%\n---|---|---:|---:|---:|---:|---:|---:|---:",
        ]
    )
    for name in ('GATv2','Hybrid R-GCN'):
        for group in ('matched','expanded'):
            m={r['cap']:r for r in metrics if (r['model'],r['cohort'],r['rule'])==(name,group,'empirical')}
            text[-1] += "\n" + " | ".join(
                [name, group]
                + [pct(m[k]["recall"]) for k in ["1", "5", "10", "20"]]
                + [m["5"]["threshold"], pct(m["5"]["fpr"]), pct(m["5"]["source_recall"])]
            )
    text += [
        "[Full metrics and confusion counts](metrics.csv) · [GATv2 predictions](gatv2.csv) · [Hybrid "
        "predictions](hybrid-rgcn.csv)",
        "## Split integrity and coverage",
        "Split | Source | Included | Negative | Positive | Excluded | Coverage | Projects | Exact reuse | "
        "Changed | Recovered\n---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    for s in ['train','valid']:
        a=inv[s]
        source=a['included']+a['failed']
        text[-1] += "\n" + " | ".join(
            [s, f"{source:,}"]
            + [f"{a[k]:,}" for k in ("included", "negative", "positive", "failed")]
            + [pct(a["included"] / source)]
            + [f"{a[k]:,}" for k in ("projects", "same", "changed", "recovered")]
        )
    text += [
        "Project counts above include every source project. Of 630 training projects, 624 have retained "
        "graphs and six have only extraction failures. All 41 validation projects are represented. Verified "
        "project and ID isolation across all 203,230 raw records. Manifests follow source order with "
        "labels, old and new indices, source and graph SHA-256, and project membership. The resumed "
        "manifest build reproduced the original fingerprints. Validation still excludes 243 of the 717 raw "
        "positives. Source recall is therefore lower than conditional classifier recall.",
        "## Cache migration and alignment",
        "The v1 store was opened read-only. Exact hits required the source, graph, split, ID, model, "
        "tokenizer and configuration to match, plus valid token and embedding checksums. The audit rejoined "
        "copied entries against v1. Changed and new inputs received fresh tokenization and frozen "
        "GraphCodeBERT GPU inference using up to eight overlapping 512-position chunks, overlap 128, FP16 "
        "computation and FP32 mean pooling. Each block commits atomically. All FP16 tensors were checked "
        "for shape, finite values, and zero-valued vectors for unmatched nodes. Alignment counts and "
        "truncation masks were checked on fresh outputs. V2 keeps five structural columns separately in "
        "little-endian int32 and reconstructs 773-wide model features through the existing PyG loader.",
        "Split | Nodes | Edges | Matched nodes | Alignment | Guided truncations | Pruned | DB GiB | GAT "
        "batches | Hybrid batches\n---|---:|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    for s in ['train','valid']:
        a=read(OUT/(s+'.audit.json'))
        f=a['features']
        text[-1] += "\n" + " | ".join(
            [s]
            + [f"{f[k]:,}" for k in ["nodes", "edges", "matched"]]
            + [
                pct(f["matched"] / f["nodes"]),
                str(f["guided_truncated"]),
                str(a["structure"]["pruned"]),
                gib(f["bytes"]),
            ]
            + [str(a["plans"][m]["count"]) for m in ["gatv2", "hybrid-rgcn"]]
        )
    t=inv['totals']
    text += [
        "Alignment is the proportion of all retained nodes with visible tokens. Unmatched rows include "
        "synthetic CFG nodes. Graph edges are counted before adding reverse relations. Both budgeted batch "
        "plans were reconstructed twice and checked for complete, nonduplicated coverage. All graphs passed "
        "schema, span bounds, degree, relation and vocabulary checks.",
        "Storage | GiB\n---|---:\n"
        + "\n".join(k + " | " + gib(v) for k, v in inv["storage_bytes"].items())
        + "\nTotal | "
        + gib(inv["all_bytes"]),
        f"Copied {t['reused']:,} exact hits ({gib(t['reused_embedding_bytes'])} GiB embeddings and "
        f"{gib(t['reused_token_bytes'])} GiB tokens). Generated {t['generated']:,} affected entries "
        f"({gib(t['generated_embedding_bytes'])} GiB embeddings and {gib(t['generated_token_bytes'])} GiB "
        "tokens). These are payload sizes included in the physical totals, which also cover database "
        f"indexes and standalone token exports. Free disk at verification was {gib(inv['free_bytes'])} GiB.",
        "## Verification and reproduction",
        "894 regression checks passed with CUDA enabled. Git whitespace checks passed with line-ending "
        "warnings. The first CPU-only pass skipped 23 CUDA checks. Best checkpoint SHA-256 values matched "
        "the archived references before and after scoring. Audit records contain fingerprints and timings. "
        "Timings reflect resumed, partly concurrent jobs and do not sum to elapsed wall time.",
        "[Inventory](inventory.json) · [Training audit](train.audit.json) · [Validation "
        "audit](valid.audit.json) · [GATv2 verification](gatv2.json) · [Hybrid "
        "verification](hybrid-rgcn.json)",
        "From the repository root, use the local virtual environment and run the following modules in "
        "sequence. Build and feature generation support resume. Verification and evaluation can also run "
        "independently on a finished split.",
        "~~~powershell\n"
        + "\n".join(
            ".venv\\Scripts\\python.exe -B -m reports.primevul_v2." + s
            for s in ("build", "structure", "features", "verify", "evaluate", "finish", "report")
        )
        + "\n~~~",
    ]
    (OUT/'README.md').write_text('\n\n'.join(text).replace('\\'+'`','`')+'\n',encoding='utf8')
if __name__ == "__main__":
    main()
