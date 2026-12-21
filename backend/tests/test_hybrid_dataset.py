"""Synthetic hybrid alignment with shuffled graph storage and ragged chunks."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards
from backend.ml.graphs.batching import GraphBudgetBatchSampler
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
from backend.ml.models.hybrid_dataset import HybridDataset, make_hybrid_collate_fn

COLLATE = make_hybrid_collate_fn(SimpleNamespace(pad_token_id=1, unk_token_id=3))


def row(key, label, token, count=1):
    chunk = dict(input_ids=[0, token, 2], node_ids=[], dfg_to_code=[], dfg_to_dfg=[])
    return dict(idx=key, target=label, chunks=[chunk] * count, split="train")


def inputs(tmp_path, rows, **kwargs):
    path = tmp_path / "inputs.jsonl"
    path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
    return GraphCodeBERTDataset(path, **kwargs)


def graph(key, label, split="train"):
    return Data(function_id=key, split=split, y=torch.tensor([label]), x=torch.ones(2, 5),
                edge_index=torch.tensor([[0], [1]]), edge_type=torch.tensor([1]))


def test_join_by_typed_id_not_row_and_chunk_ownership(tmp_path):
    rows = [row(7, 0, 4, 2), row("7", 1, 5), row(71, 1, 6, 3)]
    rows[1]["function_id"] = rows[1].pop("idx")
    graphs = [graph("7", 1), graph(71, 1), graph(7, 0)]
    pairs = HybridDataset(inputs(tmp_path, rows), graphs)
    batch, = DataLoader(pairs, batch_size=3, collate_fn=COLLATE)
    assert batch["function_ids"] == batch["graphs"].function_id == [7, "7", 71]
    assert batch["function_index"].tolist() == [0, 0, 1, 2, 2, 2]
    assert batch["input_ids"][:, 1].tolist() == [4, 4, 5, 6, 6, 6]
    assert batch["graphs"].y.tolist() == batch["targets"].tolist() == [0, 1, 1]
    assert batch["split"] == "train" and batch["graphs"].split == ["train"] * 3


def test_missing_graph_is_explicit_and_skip_preserves_order(tmp_path):
    data = inputs(tmp_path, [row(3, 0, 4), row(7, 1, 5), row(8, 0, 6)])
    graphs = [graph(8, 0), graph(3, 0)]
    with pytest.raises(ValueError, match="missing graph.*7"):
        HybridDataset(data, graphs)
    pairs = HybridDataset(data, graphs, missing_graph="skip")
    assert pairs.missing_graph_ids == (7,)
    assert [g.function_id for _, g in pairs] == [3, 8]
    assert [item["index"] for item, _ in pairs] == [0, 2]
    with pytest.raises(ValueError, match="no aligned"):
        HybridDataset(data, [], missing_graph="skip")


def test_bucket_width_follows_join_and_preserves_windows(tmp_path):
    from backend.ml.training.graph_training import GraphTrainingDataset

    rows = [row(i, 0, 4) for i in range(6)]
    for r, width in zip(rows, [0, 3, 2, 0, 1, 0], strict=False):
        r["chunks"][0]["node_ids"] = [4] * width
    pairs = HybridDataset(inputs(tmp_path, rows), [graph(i, 0) for i in range(5, 0, -1)],
                          missing_graph="skip")
    sampler = GraphBudgetBatchSampler(GraphTrainingDataset(pairs), max_graphs=2, bucket_size=4)
    assert list(sampler) == [[2, 3], [1, 0], [4]]
    assert list(sampler) == list(sampler)


@pytest.mark.parametrize("rows,graphs,reason", [
    ([row(7, 0, 4)], [graph(7, 1)], "label mismatch"),
    ([row(7, 0, 4)], [graph(7, 0, "valid")], "split mismatch"),
    ([row(7, 0, 4)], [graph(7, 0), graph(8, 0, "test")], "split mismatch"),
    ([row(7, 0, 4)] * 2, [graph(7, 0)], "duplicate input"),
    ([row(7, 0, 4)], [graph(7, 0)] * 2, "duplicate graph"),
    ([row(7, 0, 4) | {"function_id": "7"}], [graph(7, 0)], "conflicting"),
    ([row(None, 0, 4)], [graph(0, 0)], "function_id"),
    ([row(7, True, 4)], [graph(7, 1)], "binary label"),
])
def test_mismatches_cannot_be_skipped(tmp_path, rows, graphs, reason):
    with pytest.raises(ValueError, match=reason):
        HybridDataset(inputs(tmp_path, rows), graphs, missing_graph="skip")


def test_explicit_file_split_for_legacy_rows(tmp_path):
    legacy = row(1, 1, 4)
    del legacy["split"]
    graphs = [graph(1, 1, "valid")]
    with pytest.raises(ValueError, match="explicit split"):
        HybridDataset(inputs(tmp_path, [legacy]), graphs)
    pairs = HybridDataset(inputs(tmp_path, [legacy], split="valid"), graphs)
    assert pairs[0][0]["split"] == "valid"
    with pytest.raises(ValueError, match="split mismatch"):
        HybridDataset(inputs(tmp_path, [row(1, 1, 4)], split="valid"), graphs)


def test_deterministic_budget_batches_over_reordered_shards(tmp_path):
    rows = [row(i, i % 2, 10 + i, 1 + i % 3) for i in range(12)]
    records = [
        GraphRecord(function_id=i, split="train", graph=dict(
            label=i % 2, nodes=[dict(id=j, type="IF_MERGE", graph_type="CFG") for j in range(1 + i % 3)],
            edges=[dict(source=0, target=0, type="CFG_LOOP_BACK")]))
        for i in reversed(range(12))
    ]
    path = tmp_path / "train"
    write_graph_shards(records, path, split="train", shard_size=3)
    graphs = LazyPyGDataset(path, None, NodeTypeVocabulary.fit(records), split="train",
                            semantic_dim=0, add_reverse=True)
    pairs = HybridDataset(inputs(tmp_path, rows), graphs)

    def run():
        sampler = GraphBudgetBatchSampler(pairs, max_nodes=5, max_edges=6, shuffle=True, seed=91)
        order = []
        for batch in DataLoader(pairs, batch_sampler=sampler, collate_fn=COLLATE):
            g = batch["graphs"]
            assert g.num_nodes <= 5 and g.num_edges <= 6
            assert batch["function_ids"] == g.function_id
            assert torch.equal(batch["targets"], g.y.float())
            assert batch["input_ids"][:, 1].tolist() == [10 + g.function_id[i] for i in batch["function_index"]]
            order.append(g.function_id)
        return order

    first = run()
    assert first == run()
    assert sorted(i for batch in first for i in batch) == list(range(12))


def test_join_does_not_load_embeddings_or_hide_missing_cache(tmp_path):
    record = GraphRecord(function_id=7, split="train", graph=dict(
        label=0, nodes=[dict(id=2, type="FUNCTION_EXIT", graph_type="CFG")]))
    folder = tmp_path / "train"
    write_graph_shards([record], folder, split="train")
    graphs = LazyPyGDataset(folder, tmp_path / "missing.db", NodeTypeVocabulary.fit([record]), split="train")
    pairs = HybridDataset(inputs(tmp_path, [row(7, 0, 5)]), graphs, missing_graph="skip")
    assert len(pairs) == 1 and pairs.graph_size(0) == (1, 0)
    with pytest.raises(FileNotFoundError, match="missing embedding cache"):
        pairs[0]
