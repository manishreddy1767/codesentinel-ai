"""Rebuild production metadata from frozen release and validation evidence only."""
import csv
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / "artifacts/primevul_v2"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def select(rows):
    # Treat tied scores as indivisible. Keep the highest threshold at equal recall.
    positives = sum(y for _, y in rows)
    negatives = len(rows) - positives
    require(positives and negatives, "both classes required")
    best = None
    tp = fp = 0
    for score, group in groupby(sorted(rows, reverse=True), key=lambda pair: pair[0]):
        for _, label in group:
            tp += label
            fp += 1 - label
        if fp * 20 > negatives:
            break
        if best is None or tp > best["tp"]:
            best = dict(threshold=score, tp=tp, fp=fp, fn=positives-tp, tn=negatives-fp)
    require(best is not None, "no feasible threshold")
    return best


def main():
    primary = read(HERE / "manifest.json")["models"]["primary"]
    for key in ("checkpoint", "configuration", "vocabulary", "source"):
        require(sha(ROOT / primary[key]["path"]) == primary[key]["sha256"], key)
    cfg = read(HERE / "primary.json")
    require(primary["epoch"] == cfg["selection"]["best_epoch"] == 2, "wrong epoch")
    folder = (ROOT / primary["source"]["path"]).parent
    scores = folder / "validation_epoch_02.csv"
    source = V2 / "manifests/valid.jsonl"
    features = V2 / "features"
    spec = read(features / "development/valid.verified.json")["spec"]
    require(spec["split"] == "valid" and spec["manifest"] == sha(source), "validation identity")
    require(spec["pipeline"] == sha(ROOT / "artifacts/features/primevul_project_disjoint/cache.py"), "pipeline")
    require(spec["vocabulary"] == primary["vocabulary"]["sha256"] == sha(features / "node_types.json"), "vocab")
    with source.open("rb") as stream:
        labels = {str(row["function_id"]): row["label"] for row in map(json.loads, stream) if row["split"] == "valid"}
    rows = []
    with scores.open(newline="", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            label = int(r["label"])
            require(r["split"] == "valid" and labels.pop(r["function_id"]) == label, "split or label mismatch")
            score = float(r["probability"])
            require(0 <= score <= 1 and math.isfinite(float(r["logit"])), "invalid prediction")
            rows.append((score, label))
    require(not labels and len(rows) == 15567, "incomplete validation cohort")
    result = select(rows)
    require(result == dict(threshold=0.642432451248169, tp=259, fp=750, tn=14343, fn=215), "release metrics")
    policy = dict(selected_on="validation", objective="recall_at_fpr_5pct", comparison=">=",
                  score="sigmoid", epoch=2, checkpoint_sha256=primary["checkpoint"]["sha256"],
                  validation_sha256=spec["manifest"], predictions_sha256=sha(scores), **result)
    dump(HERE / "hybrid_policy.json", policy)
    contract = dict(grammar="auto", coarsen=True, max_nodes=512, max_edges=2048, add_reverse=True,
                    options=spec["options"], semantic_dim=768, input_dim=773, dfg="retained",
                    pooling="mean-visible", storage="float16", migration=spec["migration"])
    production = dict(name=primary["name"], epoch=2, languages=["c", "cpp"],
                      checkpoint=primary["checkpoint"], vocabulary=primary["vocabulary"],
                      architecture=cfg["architecture"], preprocessing=contract,
                      relations=read(features / "relations.json"),
                      fingerprints={k: spec[k] for k in ("model", "tokenizer", "configuration", "pipeline")},
                      policy=policy)
    dump(HERE / "production.json", production)
    print("Production manifest SHA-256", sha(HERE / "production.json"))


if __name__ == "__main__":
    main()
