"""Round trips and lazy access with synthetic, temporary graph stores."""

import json
import pickle

import pytest

from backend.ml.graphs import GraphLimits, GraphRecord, ShardedGraphDataset, prune_cpg, write_graph_shards
from backend.ml.graphs.extraction import extract_function, extract_shards


@pytest.fixture
def records():
    result = []
    for i, function_id in enumerate((0, "0", "π", 731, "cpp:23")):
        language = "cpp" if i % 2 else "c"
        extracted = extract_function(f"int f(int x) {{ x += {i}; return x; }}", language, i % 2)
        graph, report = prune_cpg(extracted.graph, GraphLimits(max_nodes=12 if i % 2 else 512))
        result.append(GraphRecord(
            function_id=function_id, graph=graph, language=language, split="train", line=i + 1, pruning=report,
        ))
    return result


@pytest.mark.parametrize("size", [1, 2, 5, 10])
def test_random_access_round_trip(tmp_path, records, size):
    output = tmp_path / "train"
    assert write_graph_shards(iter(records), output, split="train", shard_size=size) == len(records)
    expected = (len(records) + size - 1) // size
    assert len(list(output.glob("*.jsonl"))) == len(list(output.glob("*.idx"))) == expected
    dataset = ShardedGraphDataset(output, split="train")
    assert len(dataset) == len(records)
    for i in (4, 0, 2, 3, 1, -1, -5):
        assert dataset[i] == records[i]
    assert list(pickle.loads(pickle.dumps(dataset))) == records
    for i in (5, -6):
        with pytest.raises(IndexError):
            dataset[i]


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_ingest_extraction_json_preserves_identity(tmp_path, split):
    extracted = extract_function("int f(){return 1;}", "cpp", 1, limits=GraphLimits(max_nodes=8))
    row = {"idx": "0007", "line": 21, **json.loads(extracted.model_dump_json())}
    output = tmp_path / split
    write_graph_shards([row], output, split=split)
    item = ShardedGraphDataset(output)[0]
    assert (item.function_id, item.split, item.graph.label, item.line) == ("0007", split, 1, 21)
    assert item.graph == extracted.graph and item.pruning == extracted.pruning
    with pytest.raises(ValueError, match="requested"):
        ShardedGraphDataset(output, split="train" if split != "train" else "test")


def test_reader_only_opens_requested_shard_and_record(tmp_path, records):
    output = tmp_path / "graphs"
    write_graph_shards(records, output, split="train", shard_size=2)
    (output / "graph-shard-000000.idx").write_bytes(b"")
    data = output / "graph-shard-000001.jsonl"
    data.write_bytes(b"!" + data.read_bytes()[1:])
    dataset = ShardedGraphDataset(output)
    assert dataset[4] == records[4]
    assert dataset[3] == records[3]
    with pytest.raises(ValueError, match="truncated graph index"):
        dataset[0]
    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset[2]
    data.write_bytes(b"")
    with pytest.raises(ValueError, match="extent"):
        dataset[3]


def test_incomplete_store_is_not_published(tmp_path, records):
    for reason, invalid in [
        ("duplicate", records[0]),
        ("belongs to", records[1].model_copy(update={"split": "test"})),
        ("invalid graph record", None),
        ("function_id", {"graph": records[1].graph}),
    ]:
        output = tmp_path / reason
        with pytest.raises(ValueError, match=reason):
            write_graph_shards([records[0], invalid], output, split="train", shard_size=1)
        with pytest.raises(FileNotFoundError):
            ShardedGraphDataset(output)


def test_empty_store_and_overwrite_protection(tmp_path, records):
    output = tmp_path / "empty"
    with pytest.raises(ValueError):
        write_graph_shards([], output, split="test", shard_size=0)
    assert write_graph_shards([], output, split="test") == 0
    with pytest.raises(FileExistsError):
        write_graph_shards(records, output, split="train")
    assert list(ShardedGraphDataset(output, split="test")) == []


def test_resume_replays_and_verifies_only_committed_prefix(tmp_path, records):
    out = tmp_path / "train"

    def interrupted():
        yield from records[:3]
        raise InterruptedError

    with pytest.raises(InterruptedError):
        write_graph_shards(interrupted(), out, split="train", shard_size=2)
    with pytest.raises(FileNotFoundError):
        ShardedGraphDataset(out)
    kwargs = dict(split="train", shard_size=2, resume=True)
    with pytest.raises(ValueError, match="changed"):
        write_graph_shards(records[::-1], out, **kwargs)
    with pytest.raises(ValueError, match="resume"):
        write_graph_shards(records, out, split="train", shard_size=3, resume=True)
    assert write_graph_shards(records, out, **kwargs) == len(records)
    assert write_graph_shards(records, out, **kwargs) == len(records)
    assert list(ShardedGraphDataset(out)) == records


def test_sibling_splits_reject_relabelled_function_ids(tmp_path, records):
    write_graph_shards(records[:1], tmp_path / "train", split="train")
    valid = records[1].model_copy(update={"split": "valid"})
    write_graph_shards([valid], tmp_path / "valid", split="valid")
    assert ShardedGraphDataset(tmp_path / "valid")[0].function_id == "0"
    collision = records[0].model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="another split"):
        write_graph_shards([collision], tmp_path / "test", split="test")
    with pytest.raises(FileNotFoundError):
        ShardedGraphDataset(tmp_path / "test")
    assert list(ShardedGraphDataset(tmp_path / "train")) == records[:1]


def test_resume_extraction_skips_committed_work_and_rewinds_failures(tmp_path, monkeypatch):
    from backend.ml.graphs import extraction

    source = tmp_path / "input.jsonl"
    rows = [{"idx": i, "func": f"int f{i}(int x){{return x + {i};}}", "target": i % 2} for i in range(7)]
    rows[1]["func"] = "void broken(){"
    rows[4]["split"] = "test"
    source.write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "train"
    options = dict(split="train", shard_size=2, coarsen=True, limits=GraphLimits(max_nodes=5))
    calls = []

    def interrupted(code, *args, **kwargs):
        calls.append(code)
        if code == rows[5]["func"]:
            raise InterruptedError
        return extract_function(code, *args, **kwargs)

    monkeypatch.setattr(extraction, "extract_function", interrupted)
    with pytest.raises(InterruptedError):
        extract_shards(source, out, **options)
    with pytest.raises(FileNotFoundError):
        ShardedGraphDataset(out)
    with pytest.raises(ValueError, match="resume"):
        extract_shards(source, out, resume=True, **(options | {"coarsen": False}))
    calls.clear()

    def tracked(code, *args, **kwargs):
        calls.append(code)
        return extract_function(code, *args, **kwargs)

    monkeypatch.setattr(extraction, "extract_function", tracked)
    expected = {"extracted": 5, "failed": 2, "truncated": 5}
    assert extract_shards(source, out, resume=True, **options) == expected
    assert calls == [rows[i]["func"] for i in (3, 5, 6)]
    calls.clear()
    assert extract_shards(source, out, resume=True, **options) == expected
    assert not calls
    dataset = ShardedGraphDataset(out, split="train")
    assert [(r.function_id, r.graph.label, r.line) for r in dataset] == [
        (i, i % 2, i + 1) for i in (0, 2, 3, 5, 6)
    ]
    errors = [json.loads(line) for line in (out / "failures.jsonl").read_bytes().splitlines()]
    assert [(e["line"], e["reason"]) for e in errors] == [(2, "parse_failure"), (5, "split_mismatch")]
    source.write_text("{}")
    with pytest.raises(ValueError, match="resume"):
        extract_shards(source, out, resume=True, **options)


def test_anonymous_source_cannot_leak_between_splits(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"func": "int f(){return 0;}", "target": 1}))
    extract_shards(source, tmp_path / "train", split="train")
    assert ShardedGraphDataset(tmp_path / "train")[0].function_id.startswith("sha256:")
    with pytest.raises(ValueError, match="another split"):
        extract_shards(source, tmp_path / "valid", split="valid")


def test_resume_checks_committed_shard_before_publishing(tmp_path, records):
    out = tmp_path / "train"
    with pytest.raises(ValueError, match="duplicate"):
        write_graph_shards([*records[:2], records[0]], out, split="train", shard_size=2)
    data = out / "graph-shard-000000.jsonl"
    data.write_bytes(b"!" + data.read_bytes()[1:])
    with pytest.raises(ValueError, match="checksum"):
        write_graph_shards(records, out, split="train", shard_size=2, resume=True)
    assert not (out / "graph-manifest.json").exists()


def test_reader_rejects_swapped_data_even_with_matching_index(tmp_path, records):
    train, test = tmp_path / "train", tmp_path / "test"
    write_graph_shards(records[:1], train, split="train")
    write_graph_shards([records[1].model_copy(update={"split": "test"})], test, split="test")
    for path in test.glob("graph-shard-*"):
        (train / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="split mismatch"):
        ShardedGraphDataset(train)[0]
