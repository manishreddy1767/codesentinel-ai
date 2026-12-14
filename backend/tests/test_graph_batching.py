"""Synthetic graph packing and device transfer, without a model or training."""

import random

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards
from backend.ml.graphs.batching import GraphBudgetBatchSampler
from backend.ml.graphs.pyg_dataset import LazyPyGDataset


def graphs(sizes, width=4):
    items = []
    for i, (nodes, edges) in enumerate(sizes):
        src = torch.arange(edges) % nodes
        items.append(Data(x=torch.zeros(nodes, width), edge_index=torch.stack((src, (src + 1) % nodes)),
                          edge_type=torch.arange(edges) % 17, function_id=f"fn-{i}", y=torch.tensor([i % 2])))
    return items


def test_budget_boundaries_and_pyg_collation():
    items = graphs([(2, 2), (3, 4), (1, 5), (1, 2), (4, 0), (1, 0)])
    sampler = GraphBudgetBatchSampler(items, max_nodes=5, max_edges=6)
    assert list(sampler) == [[0, 1], [2], [3, 4], [5]]
    loader = DataLoader(items, batch_sampler=sampler)
    assert len(loader) == len(sampler) == 4
    seen = []
    for batch in loader:
        assert batch.num_nodes <= 5 and batch.num_edges <= 6
        src, dst = batch.edge_index
        assert torch.equal(batch.batch[src], batch.batch[dst])
        seen.extend(batch.function_id)
    assert seen == [item.function_id for item in items]


def test_shuffle_reproducible_across_epoch_and_length_queries():
    items = graphs([(i % 4 + 1, i % 7) for i in range(32)])
    kwargs = dict(max_nodes=9, max_edges=10, shuffle=True, seed=57)
    state = random.getstate()
    sampler = GraphBudgetBatchSampler(items, **kwargs)
    first = list(sampler)
    assert len(sampler) == len(first)
    assert list(sampler) == first == list(GraphBudgetBatchSampler(items, **kwargs))
    sampler.set_epoch(3)
    other = list(sampler)
    assert first != other and len(other) == len(sampler)
    assert sorted(i for batch in other for i in batch) == list(range(len(items)))
    sampler.set_epoch(0)
    assert list(sampler) == first and random.getstate() == state


@pytest.mark.parametrize("size", [(5, 1), (2, 8), (5, 8)])
def test_oversized_graph_rejection_or_explicit_singleton(size):
    items = graphs([(1, 1), size, size, (2, 2), (2, 2)])
    with pytest.raises(ValueError, match="index 1 exceeds batch budget"):
        list(GraphBudgetBatchSampler(items, max_nodes=4, max_edges=7))
    sampler = GraphBudgetBatchSampler(items, max_nodes=4, max_edges=7, oversized="singleton")
    assert list(sampler) == [[0], [1], [2], [3, 4]]
    assert [(b.num_nodes, b.num_edges) for b in DataLoader(items, batch_sampler=sampler)] == [
        (1, 1), size, size, (4, 4),
    ]


def test_empty_and_edgeless():
    assert list(GraphBudgetBatchSampler([])) == []
    sampler = GraphBudgetBatchSampler(graphs([(2, 0), (2, 0), (1, 0)]), max_nodes=4, max_edges=0)
    assert list(sampler) == [[0, 1], [2]]


@pytest.mark.parametrize("kwargs", [
    {"max_nodes": 0}, {"max_nodes": True}, {"max_edges": -1}, {"max_edges": 1.5},
    {"oversized": "skip"}, {"seed": None},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        GraphBudgetBatchSampler([], **kwargs)


def test_lazy_subset_counts_reverse_edges_without_embeddings(tmp_path):
    records = [
        GraphRecord(function_id=i, split="train", graph=dict(
            label=0, nodes=[dict(id=2, graph_type="CFG", type="IF_MERGE")],
            edges=[dict(source=2, target=2, type="CFG_LOOP_BACK")] * i,
        )) for i in range(3)
    ]
    directory = tmp_path / "train"
    write_graph_shards(records, directory, split="train", shard_size=1)
    cache = tmp_path / "absent.db"
    dataset = LazyPyGDataset(directory, cache, NodeTypeVocabulary.fit(records), split="train", add_reverse=True)
    subset = dataset[[2, 1, 0]]
    sampler = GraphBudgetBatchSampler(subset, max_edges=4)
    assert list(sampler) == [[0], [1, 2]]
    assert not cache.exists()
    assert subset.graph_size(0) == (1, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_default_budget_cuda_transfer():
    items = graphs([(512, 2048)] * 9, width=773)
    sampler = GraphBudgetBatchSampler(items)
    batches = []
    for batch in DataLoader(items, batch_sampler=sampler):
        batch = batch.to("cuda")
        assert batch.validate() and batch.x.is_cuda and batch.edge_type.is_cuda
        batches.append((batch.num_nodes, batch.num_edges))
    assert batches == [(4096, 16384), (512, 2048)]
