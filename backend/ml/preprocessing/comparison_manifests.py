"""Build the shared PrimeVul cohort for CodeBERT, GraphCodeBERT, GNN and hybrid.

python -m backend.ml.preprocessing.comparison_manifests

Join on typed function_id. Source lines are one-based, graph indices zero-based.
Freeze this cohort before feature generation. Missing features must be resolved
or reported for the entire cohort, never silently filtered per model.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

from backend.ml.graphs.shards import _INDEX, ShardedGraphDataset

SOURCE = Path("data/primevul/project_split")
STORE = Path("artifacts/cpg/primevul_project_disjoint")
OUTPUT = Path("artifacts/manifests/primevul_project_disjoint")
DEVELOPMENT = {"train": "development/train.jsonl", "valid": "development/valid.jsonl"}
HELD_OUT = "final_evaluation/test.jsonl"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identities(directory, split):
    """Stream indexed shards sequentially, checking offsets, CRCs and metadata."""
    dataset = ShardedGraphDataset(directory, split=split)
    size = dataset.manifest.shard_size
    for first in range(0, len(dataset), size):
        stem = directory / f"graph-shard-{first // size:06d}"
        with stem.with_suffix(".idx").open("rb") as index, stem.with_suffix(".jsonl").open("rb") as data:
            for i in range(first, min(first + size, len(dataset))):
                offset, length, checksum = _INDEX.unpack(index.read(_INDEX.size))
                _require(offset == data.tell(), f"{split} graph {i}: offset mismatch")
                raw = data.readline()
                _require(len(raw) == length and crc32(raw) == checksum, f"{split} graph {i}: corrupt shard")
                graph = json.loads(raw)
                _require(graph["split"] == split, f"{split} graph {i}: split mismatch")
                yield graph["line"], graph["function_id"], graph["graph"]["label"], i
            _require(not data.read(1) and not index.read(1), f"{split}: unexpected shard entries")


def _write_split(source, store, path, split, seen, owners):
    directory = store / split
    state = json.loads((directory / "graph-progress.json").read_bytes())
    _require(state["sealed"], f"{split}: incomplete extraction")
    failures = {}
    with (directory / "failures.jsonl").open("rb") as log:
        for raw in log:
            entry = json.loads(raw)
            _require(entry["line"] not in failures, f"{split}: duplicate failure")
            failures[entry["line"]] = entry
    _require(len(failures) == state["failed"], f"{split}: failure count mismatch")
    graphs = iter(_identities(directory, split))
    digest = hashlib.sha256()
    reasons = Counter()
    included = excluded = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    exclusions = path.with_suffix(".excluded.jsonl")
    with source.open("rb") as rows, path.open("xb") as keep, exclusions.open("xb") as drop:
        for line, raw in enumerate(rows, 1):
            digest.update(raw)
            row = json.loads(raw)
            fid, project, label = row["idx"], row["project"], row["target"]
            where = f"{split} line {line}"
            _require(type(fid) in (int, str) and str(fid).strip() and fid not in seen,
                     f"{where}: invalid or duplicate ID")
            seen.add(fid)
            _require(owners.setdefault(project, split) == split, f"{where}: project overlap")
            _require(row.get("split", split) == split and type(label) is int and label in (0, 1),
                     f"{where}: invalid split or label")
            item = dict(function_id=fid, split=split, source_line=line)
            failure = failures.pop(line, None)
            if failure is not None:
                # The generic shard writer records identity only. PrimeVul's
                # enriched logs additionally carry project and class.
                _require((failure["split"], failure["function_id"]) == (split, fid)
                         and failure.get("label", label) == label
                         and failure.get("project", project) == project, f"{where}: failure mismatch")
                item["reason"] = failure["reason"]
                reasons[item["reason"]] += 1
                excluded += 1
                target = drop
            else:
                match = next(graphs, None)
                _require(match is not None and match[:3] == (line, fid, label),
                         f"{where}: missing graph or source/graph mismatch")
                _require(row["func"].strip(), f"{where}: empty source")
                item["graph_index"] = match[3]
                included += 1
                target = keep
            target.write(json.dumps(item, separators=(",", ":")).encode() + b"\n")
    _require(not failures and next(graphs, None) is None, f"{split}: unmatched records")
    _require(digest.hexdigest() == state["options"]["sha256"], f"{split}: source changed")
    _require(included + excluded == state["line"] and included == state["manifest"]["count"],
             f"{split}: inconsistent totals")
    return dict(included=included, excluded=excluded, reasons=dict(reasons),
                source_sha256=digest.hexdigest(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                exclusions_sha256=hashlib.sha256(exclusions.read_bytes()).hexdigest())


def build(source=SOURCE, store=STORE, output=OUTPUT):
    """Publish only after the complete disjointness and identity audit succeeds."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen, owners, summary = set(), {}, {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "cohort"
        for split, relative in {**DEVELOPMENT, "test": HELD_OUT}.items():
            summary[split] = _write_split(source / f"primevul_{split}.jsonl", store,
                                          staging / relative, split, seen, owners)
            print(split, summary[split]["included"], summary[split]["excluded"], flush=True)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        staging.rename(output)
    return summary


def _read(root, split, relative):
    stats = json.loads((root / "summary.json").read_bytes())[split]
    raw = (root / relative).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == stats["sha256"], "manifest checksum mismatch")
    for line in raw.splitlines():
        item = json.loads(line)
        _require(item["split"] == split, "manifest split mismatch")
        yield item


def development_manifest(split, root=OUTPUT):
    """Only train is for fitting. Use valid for tuning and threshold selection."""
    if split not in DEVELOPMENT:
        raise ValueError("development permits train and valid only")
    return _read(root, split, DEVELOPMENT[split])


def final_evaluation_manifest(root=OUTPUT):
    """Open held-out IDs only after model and threshold selection."""
    return _read(root, "test", HELD_OUT)


if __name__ == "__main__":
    build()
