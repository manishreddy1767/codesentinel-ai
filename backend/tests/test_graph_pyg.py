"""Synthetic CPG conversion and PyG batching checks."""

from dataclasses import replace

import pytest
import torch
from torch_geometric.data import Batch, Data

from backend.ml.embeddings.node_embeddings import NodeEmbeddings
from backend.ml.graphs import GraphRecord, NodeTypeVocabulary
from backend.ml.graphs.extraction import extract_function
from backend.ml.graphs.pyg import to_pyg_data, validate_pyg_data


@pytest.fixture
def example():
    span = dict(start_byte=3, end_byte=10, start_line=1, end_line=1)
    record = GraphRecord(function_id=7, split="train", graph=dict(
        label=1,
        nodes=[
            dict(id=50, graph_type="AST", type="return_statement", span=span),
            dict(id=4, graph_type="CFG", type="return_statement", span=span),
            dict(id=13, graph_type="CFG", type="FUNCTION_EXIT"),
        ],
        edges=[dict(source=50, target=4, type="AST_CFG"), dict(source=4, target=13, type="CFG_RETURN")],
    ))
    embeddings = NodeEmbeddings(
        node_ids=(50, 4, 13), embeddings=torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.float16),
        token_counts=torch.tensor([2, 2, 0]), truncated_mask=torch.tensor([True, False, False]), truncated=True,
    )
    return record, embeddings, NodeTypeVocabulary.fit([record])


def test_combined_features_and_reverse_edges(example):
    data = to_pyg_data(*example, semantic_dim=2, add_reverse=True)
    assert isinstance(data, Data) and data.validate()
    assert data.x.dtype == torch.float32 and data.x.shape == (3, 7)
    assert data.x.tolist() == [[1, 2, 1, 0, 0, 1, 7], [3, 4, 3, 0, 1, 1, 7], [0, 0, 2, 0, 1, 0, 0]]
    assert data.edge_index.dtype == data.edge_type.dtype == data.y.dtype == torch.long
    assert data.edge_index.tolist() == [[0, 1, 1, 2], [1, 2, 0, 1]]
    assert data.edge_type.tolist() == [15, 7, 32, 24]
    assert data.matched.tolist() == [True, True, False]
    assert data.truncated_mask.tolist() == [True, False, False]
    assert data.function_id == 7 and data.y.tolist() == [1]


def test_batch_mixed_ids_label_isolation_and_offsets(example):
    record, embeddings, vocab = example
    other = GraphRecord(function_id="7", split="test", graph=record.graph.model_dump() | {"label": 0})
    first = to_pyg_data(*example)
    second = to_pyg_data(other, embeddings, vocab)
    assert torch.equal(first.x, second.x)
    batch = Batch.from_data_list([first, second])
    assert batch.validate() and batch.function_id == batch["function_id"] == [7, "7"]
    assert batch.y.tolist() == [1, 0] and batch.split == ["train", "test"]
    assert batch.edge_index.tolist() == [[0, 1, 3, 4], [1, 2, 4, 5]]
    assert batch.edge_type.tolist() == [15, 7, 15, 7]
    assert [d.function_id for d in batch.to_data_list()] == [7, "7"]


def test_empty_edges_and_unknown_type(example):
    _, emb, vocab = example
    isolated = GraphRecord(function_id="0001", split="valid", graph=dict(
        nodes=[dict(id=13, graph_type="CFG", type="IF_MERGE")], label=0))
    row = replace(emb, node_ids=(13,), embeddings=emb.embeddings[-1:].float(),
                  token_counts=emb.token_counts[-1:], truncated_mask=emb.truncated_mask[-1:])
    data = to_pyg_data(isolated, row, vocab)
    assert data.function_id == "0001"
    assert data.edge_index.shape == (2, 0) and data.edge_type.shape == (0,)
    assert data.x.shape == (1, 7) and not data.x.count_nonzero()


def test_extracted_cpg_preserves_def_use_and_feature_rows():
    graph = extract_function("int f(int x){return x+1;}", "c", 1, coarsen=True).graph
    record = GraphRecord(function_id="c:42", split="train", graph=graph)
    vocab = NodeTypeVocabulary.fit([record])
    n = len(graph.nodes)
    counts = torch.tensor([int(node.span is not None) for node in graph.nodes])
    semantic = torch.arange(n * 8, dtype=torch.float32).reshape(n, 8) * counts[:, None]
    emb = NodeEmbeddings(tuple(node.id for node in graph.nodes), semantic, counts,
                         torch.zeros(n, dtype=torch.bool), False)
    data = to_pyg_data(record, emb, vocab, add_reverse=True)
    assert data["function_id"] == "c:42"
    assert torch.equal(data.x[:, :8], semantic)
    assert data.x[:, 8].tolist() == list(vocab.encode(graph))
    links = data.edge_index[:, data.edge_type == 14]
    assert links.shape == (2, 1)
    assert [graph.nodes[i].type for i in links[:, 0].tolist()] == ["DEF", "USE"]
    assert torch.equal(links.flip(0), data.edge_index[:, data.edge_type == 31])


@pytest.mark.parametrize("change", [
    {"node_ids": (4, 50, 13)}, {"embeddings": torch.ones(2, 2)}, {"embeddings": torch.zeros(3)},
    {"embeddings": torch.zeros(3, 0)}, {"embeddings": torch.zeros(3, 2, dtype=torch.long)},
    {"embeddings": torch.full((3, 2), float("nan"))}, {"embeddings": torch.ones(3, 2)},
    {"token_counts": torch.tensor([-1, 1, 0])}, {"truncated_mask": torch.tensor([0, 1, 0])},
])
def test_reject_bad_semantic_inputs(example, change):
    record, emb, vocab = example
    with pytest.raises(ValueError):
        to_pyg_data(record, replace(emb, **change), vocab)


def test_reject_wrong_encoder_width(example):
    with pytest.raises(ValueError, match="semantic_dim"):
        to_pyg_data(*example, semantic_dim=768)


@pytest.mark.parametrize("field,value", [
    ("edge_index", torch.tensor([[0, 1], [1, 3]])), ("edge_index", torch.tensor([[-1, 1], [1, 2]])),
    ("edge_index", torch.zeros(2, 2)), ("edge_index", torch.zeros(3, 2, dtype=torch.long)),
    ("edge_type", torch.tensor([1, 17])), ("edge_type", torch.tensor([-1, 1])),
    ("edge_type", torch.tensor([1])), ("edge_type", torch.ones(2)),
    ("y", torch.tensor([2])), ("y", torch.ones(1)), ("x", torch.ones(3, 7, dtype=torch.float16)),
])
def test_validate_corrupted_data(example, field, value):
    data = to_pyg_data(*example)
    data[field] = value
    with pytest.raises(ValueError, match=field):
        validate_pyg_data(data, semantic_dim=2)
