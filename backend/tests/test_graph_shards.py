"""Round trips and lazy access with synthetic, temporary graph stores."""

import json
import pickle

import pytest

from backend.ml.graphs import GraphLimits, GraphRecord, ShardedGraphDataset, prune_cpg, write_graph_shards
from backend.ml.graphs.extraction import extract_function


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
