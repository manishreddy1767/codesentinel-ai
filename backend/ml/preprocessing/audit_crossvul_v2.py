"""Verify the versioned CrossVul corpus, then fit an independent train-only vocabulary."""
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from backend.ml.graphs import GraphLimits, NodeTypeVocabulary
from backend.ml.graphs.extraction import ExtractionFailure, _extract_row

from .crossvul_v2 import (
    ARCHIVE,
    FIELDS,
    OUT,
    REPO_ROOT,
    SPLITS,
    add_role,
    digest,
    history,
    identity,
    load,
    sha,
    split3,
    write,
)

DEST = REPO_ROOT / "artifacts/crossvul/v2"
OPTIONS = dict(max_length=512, overlap=128, max_chunks=8)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(out=OUT):
    info = json.loads((out / "manifest.json").read_bytes())
    roles, sources = history()
    sources["crossvul/raw/dataset.zip"] = sha(ARCHIVE)
    check(info["inputs"] == sources, "input changed")
    for name in (*SPLITS, "quarantine"):
        check(sha(out / f"{name}.jsonl") == info["output_sha256"][name], "partition changed")
    labels = defaultdict(set)
    seen = set()
    ids = set()
    commits = set()
    projects = set()
    stats = Counter()
    for split in SPLITS:
        for row in load(out / f"{split}.jsonl"):
            keys = identity(row)
            check(all(row[key] == value for key, value in keys.items()), "invalid source identity")
            check(split == row["split"] == split3(keys["commit_id"]), "split drift")
            check(row["dataset_version"] == "crossvul-v2" and row["idx"] not in ids, "dataset or ID collision")
            check(row["idx"] == int(digest("crossvul-v2:" + keys["normalized_hash"])[:15], 16), "ID drift")
            ids.add(row["idx"])
            commits.add(row["commit_id"])
            projects.add(row["project"])
            add_role(roles, keys, split)
            for field in FIELDS:
                if keys[field] != "":
                    check(roles[field, keys[field]] == {split}, f"cross-version or split leakage in {field}")
            for field in ("hash", "normalized_hash"):
                check((field, keys[field]) not in seen, f"duplicate {field}")
                seen.add((field, keys[field]))
                labels[field, keys[field]].add(row["target"])
            stats[split] += 1
    for row in load(out / "quarantine.jsonl"):
        for field in ("hash", "normalized_hash"):
            labels[field, row[field]].add(row["target"])
        stats["quarantine"] += 1
    conflicts = Counter()
    for key, values in labels.items():
        if len(values) > 1:
            check(key not in seen, "quarantined conflict retained")
            conflicts[key[0]] += 1
    check(sum(stats.values()) == info["counts"]["candidates"], "candidate accounting")
    check(all(info["counts"][s] == stats[s] for s in (*SPLITS, "quarantine")), "count drift")
    return dict(counts=stats, projects=len(projects), commits=len(commits), conflicting_groups=conflicts,
                split_sha256=info["output_sha256"])


def extract(item):
    line, row = item
    return _extract_row(row, {"line": line}, "multilingual", row["split"], True, GraphLimits())


def audit(out=OUT, dest=DEST):
    from transformers import AutoTokenizer

    from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
    from backend.ml.embeddings.embedding_cache import _tokenizer_hash
    from backend.ml.preprocessing.chunk_dataset import chunk_function

    checks = verify(out)
    print(checks, flush=True)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base", local_files_only=True, use_fast=True)
    token_sha = _tokenizer_hash(tokenizer)
    release = json.loads((REPO_ROOT / "releases/v1.0/production.json").read_bytes())
    check(token_sha == release["fingerprints"]["tokenizer"], "tokenizer mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    counts = defaultdict(Counter)
    types = defaultdict(Counter)
    failures = Counter()
    ids = set()

    def records(split, pool, stream):
        rows = enumerate(load(out / f"{split}.jsonl"), 1)
        while batch := list(islice(rows, 96)):
            for (_, row), graph in zip(batch, pool.map(extract, batch, chunksize=4), strict=True):
                lang = row["language"]
                key = f"{split}/{lang}/{row['target']}"
                count = counts[key]
                count["rows"] += 1
                code = row["func"]
                _, cut = chunk_function(code, tokenizer, **OPTIONS)
                count["plain_cut"] += int(cut)
                audit_row = dict(idx=row["idx"], split=split, language=lang, target=row["target"], plain_cut=cut)
                if isinstance(graph, ExtractionFailure):
                    failures[graph.reason] += 1
                    audit_row.update(failure=graph.reason)
                else:
                    check(graph.function_id == row["idx"] and graph.split == split and graph.language == lang
                          and int(graph.graph.label) == row["target"], "graph identity")
                    check(graph.function_id not in ids, "duplicate graph ID")
                    ids.add(graph.function_id)
                    count["graphs"] += 1
                    count["pruned"] += int(graph.pruning.truncated)
                    count["nodes"] += len(graph.graph.nodes)
                    types[key].update((n.graph_type, n.type) for n in graph.graph.nodes)
                    guided = align_cpg_to_bpe(code, graph.graph, tokenizer, **OPTIONS)
                    count["guided_cut"] += int(guided.truncated)
                    audit_row.update(guided_cut=guided.truncated, pruned=graph.pruning.truncated,
                                     graph_sha256=digest(graph.graph.model_dump_json()))
                    yield graph
                stream.write(json.dumps(audit_row, sort_keys=True) + "\n")
            if len(ids) // 1000 != (len(ids) - len(batch)) // 1000:
                print(split, len(ids), flush=True)

    path = dest / "node_types.json"
    with ProcessPoolExecutor(max_workers=4) as pool, (dest / "graph_audit.jsonl").open("x", encoding="utf8") as stream:
        vocab = NodeTypeVocabulary.fit(records("train", pool, stream))
        vocab.save(path)
        check(NodeTypeVocabulary.load(path) == vocab, "vocabulary round trip")
        pinned = sha(path)
        for split in ("valid", "test"):
            for _ in records(split, pool, stream):
                pass
    check(sha(path) == pinned, "vocabulary changed during holdout audit")
    fitted = set(vocab.entries)
    unknown = Counter()
    train_types = set()
    for key, histogram in types.items():
        if key.startswith("train/"):
            train_types.update(histogram)
        for pair, freq in histogram.items():
            if pair not in fitted:
                counts[key]["unknown"] += freq
                unknown["/".join(pair)] += freq
    check(fitted == train_types, "non-training entry in vocabulary")
    summary = dict(integrity=checks, tokenizer=token_sha, options=OPTIONS, limits=GraphLimits().model_dump(),
                   vocabulary_sha256=pinned, known_types=len(fitted), unknown_types=unknown,
                   graph_audit_sha256=sha(dest / "graph_audit.jsonl"), failures=failures, groups=counts)
    write(dest / "audit.json", [summary])
    print("graphs", len(ids), "known", len(fitted), "unknown", unknown, "failures", failures, flush=True)


if __name__ == "__main__":
    audit()
