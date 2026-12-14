"""Training-only node type indexing and persistence."""

import json

import pytest

from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards


def record(idx, *types, split="train"):
    span = dict(start_byte=0, end_byte=1, start_line=1, end_line=1)
    nodes = [dict(id=10 + i, graph_type=family, type=name, span=span)
             for i, (family, name) in enumerate(types)]
    return GraphRecord(function_id=idx, split=split, graph=dict(label=idx % 2, nodes=nodes))


def test_deterministic_family_aware_ids_and_serialization(tmp_path):
    a = record(0, ("CFG", "return_statement"), ("AST", "return_statement"))
    b = record(1, ("DFG", "USE"), ("AST", "identifier"), ("DFG", "USE"))
    vocab = NodeTypeVocabulary.fit(iter([a, b]))
    assert len(vocab) == 5
    assert vocab.encode(a.graph) == (3, 2)
    assert vocab.encode(b.graph) == (4, 1, 4)
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    vocab.save(first)
    NodeTypeVocabulary.fit([b, a, a]).save(second)
    assert first.read_bytes() == second.read_bytes()
    restored = NodeTypeVocabulary.load(first)
    assert restored == vocab
    assert restored.encode(b.graph) == (4, 1, 4)


@pytest.mark.parametrize("split", ["valid", "test"])
def test_reject_held_out_fit_and_encode_unknowns_without_growth(tmp_path, split):
    train = record(0, ("AST", "identifier"))
    other = record(1, ("CFG", "identifier"), ("AST", "identifier"), ("AST", "unseen"), split=split)
    write_graph_shards([train], tmp_path / "train", split="train")
    write_graph_shards([other], tmp_path / split, split=split)
    with pytest.raises(ValueError, match="train"):
        NodeTypeVocabulary.fit([train, other])
    with pytest.raises(ValueError, match="train"):
        NodeTypeVocabulary.from_shards(tmp_path / split)
    vocab = NodeTypeVocabulary.from_shards(tmp_path / "train")
    before = vocab.model_dump_json()
    assert vocab.unknown_id == 0
    assert vocab.encode(other.graph) == (0, 1, 0)
    assert vocab.model_dump_json() == before


def test_empty_training_records():
    with pytest.raises(ValueError, match="without training"):
        NodeTypeVocabulary.fit([])


@pytest.mark.parametrize("change", [
    {"version": 2}, {"split": "test"}, {"unknown_id": 1}, {"entries": []},
    {"entries": [["AST", "x"], ["AST", "x"]]},
    {"entries": [["CFG", "z"], ["AST", "a"]]},
    {"entries": [["other", "x"]]}, {"entries": [["AST", " "]]},
])
def test_load_rejects_invalid_mappings(tmp_path, change):
    path = tmp_path / "vocabulary.json"
    data = dict(version=1, split="train", unknown_id=0, entries=[["AST", "identifier"]])
    path.write_text(json.dumps(data | change))
    with pytest.raises(ValueError):
        NodeTypeVocabulary.load(path)
