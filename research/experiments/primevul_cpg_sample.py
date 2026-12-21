"""Run from the repo root with python -m research.experiments.primevul_cpg_sample."""

import hashlib
import heapq
import json
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

from backend.ml.graphs import GraphLimits, GraphRecord, ShardedGraphDataset, coarsen_cpg, prune_cpg, write_graph_shards
from backend.ml.graphs.extraction import ExtractionFailure, extract_function

SOURCE = Path("data/primevul/project_split/primevul_train.jsonl")
OUT = Path("artifacts/cpg/primevul_train_balanced100_seed42")
LIMITS = GraphLimits()


def sample():
    summary = json.loads(SOURCE.with_name("project_split_summary.json").read_bytes())
    assert summary["protocol"] == "primevul-project-disjoint-v1"
    pools = [[], []]
    projects = set()
    counts = Counter()
    digest = hashlib.sha256()
    with SOURCE.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            row = json.loads(raw)
            projects.add(row["project"])
            label = row["target"]
            counts[label] += 1
            rank = hashlib.sha256(f"42:{row['idx']}".encode()).digest()
            pool = pools[label]
            heapq.heappush(pool, (-int.from_bytes(rank, "big"), -line, row))
            if len(pool) > 50:
                heapq.heappop(pool)
    train = summary["records"]["train"]
    assert counts == {0: train["negative"], 1: train["positive"]}
    assert len(projects) == summary["projects"]["train"]
    rows = sorted((-line, row) for pool in pools for _, line, row in pool)
    assert len(rows) == len({r["idx"] for _, r in rows}) == 100
    return rows, digest.hexdigest()


def sizes(graph):
    return {"nodes": len(graph.nodes), "edges": len(graph.edges)}


def describe(values):
    values = sorted(values)
    return dict(total=sum(values), min=min(values), mean=statistics.mean(values),
                median=statistics.median(values), p95=values[(95 * len(values) - 1) // 100], max=max(values))


def main():
    start = perf_counter()
    rows, digest = sample()
    sampled = perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    results = []

    def records():
        for line, row in rows:
            info = dict(line=line, function_id=row["idx"], project=row["project"], label=row["target"])
            results.append(info)
            t = perf_counter()
            result = extract_function(row["func"], "auto", row["target"])
            info["language"] = result.language
            if isinstance(result, ExtractionFailure):
                info.update(reason=result.reason, detail=result.detail)
                info["seconds"] = perf_counter() - t
                continue
            try:
                coarse = coarsen_cpg(result.graph)
                graph, report = prune_cpg(coarse, LIMITS)
            except ValueError as exc:
                info.update(reason="projection_failure", detail=str(exc), seconds=perf_counter() - t)
                continue
            info.update(raw=sizes(result.graph), statement=sizes(coarse), retained=sizes(graph),
                        truncated=report.truncated, seconds=perf_counter() - t)
            yield GraphRecord(function_id=row["idx"], split="train", graph=graph, line=line,
                              language=result.language, pruning=report)

    count = write_graph_shards(records(), OUT / "train", split="train", shard_size=25)
    failures = [r for r in results if "reason" in r]
    ok = [r for r in results if "retained" in r]
    assert count == len(ok) == 100 - len(failures)
    for name, entries in [("sample", results), ("failures", failures)]:
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for entry in entries:
                print(json.dumps(entry), file=f)
    written = perf_counter()
    dataset = ShardedGraphDataset(OUT / "train", split="train")
    for record, expected in zip(dataset, ok, strict=True):
        assert (record.function_id, record.graph.label, record.line) == (
            expected["function_id"], expected["label"], expected["line"])
        assert sizes(record.graph) == expected["retained"]
        assert record.pruning.truncated == expected["truncated"]
    verified = perf_counter()
    summary = dict(
        source=str(SOURCE), source_sha256=digest, split="train",
        sampling="50 lowest SHA256(42:<idx>) per class, ties by training line",
        projects=len({r["project"] for r in results}), attempted=len(results), successes=count,
        successes_by_label=Counter(r["label"] for r in ok), languages=Counter(r["language"] for r in ok),
        failures=Counter(r["reason"] for r in failures), limits=LIMITS.model_dump(),
        pruned=sum(r["truncated"] for r in ok),
        over_limit={key: sum(r["statement"][key] > cap for r in ok)
                    for key, cap in [("nodes", LIMITS.max_nodes), ("edges", LIMITS.max_edges)]},
        stats={stage: {key: describe(r[stage][key] for r in ok) for key in ("nodes", "edges")}
               for stage in ("raw", "statement", "retained")},
        seconds=dict(sample=sampled-start, extraction_and_write=written-sampled,
                     extraction_only=sum(r["seconds"] for r in results), verify=verified-written,
                     total=verified-start),
        store_bytes=sum(f.stat().st_size for f in (OUT / "train").iterdir() if f.is_file()),
        registry_bytes=(OUT / "graph-splits.sqlite3").stat().st_size,
    )
    report = json.dumps(summary, indent=2)
    (OUT / "summary.json").write_text(report, encoding="utf-8")
    print(report)
    print("Total output bytes", sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()))


if __name__ == "__main__":
    main()
