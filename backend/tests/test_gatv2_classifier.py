"""Synthetic graph-level attention checks, without optimizer steps."""

import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from backend.ml.embeddings.node_embeddings import NodeEmbeddings
from backend.ml.graphs import GraphRecord, NodeTypeVocabulary
from backend.ml.graphs.extraction import extract_function
from backend.ml.graphs.pyg import to_pyg_data
from backend.ml.models.gatv2_classifier import GATv2Classifier
from backend.ml.models.gnn_config import GNNConfig


@pytest.fixture
def functions():
    codes = ["int f(int x){return x;}", "int g(int x){if(x) x++; return x;}"]
    records = [
        GraphRecord(function_id=i, split="train", graph=extract_function(code, "c", i, coarsen=True).graph)
        for i, code in enumerate(codes)
    ]
    vocab = NodeTypeVocabulary.fit(records)
    graphs = []
    for record in records:
        nodes = record.graph.nodes
        counts = torch.tensor([int(node.span is not None) for node in nodes])
        values = torch.randn(len(nodes), 768, generator=torch.Generator().manual_seed(42))
        embeddings = NodeEmbeddings(tuple(node.id for node in nodes), values * counts[:, None],
                                    counts, torch.zeros(len(nodes), dtype=torch.bool), False)
        graphs.append(to_pyg_data(record, embeddings, vocab, add_reverse=True))
    return graphs


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
])
def test_function_logits_and_gradients(functions, device):
    batch = Batch.from_data_list(functions).to(device)
    batch.x.requires_grad_()
    model = GATv2Classifier(GNNConfig(hidden_dim=32, num_layers=3, dropout=0)).to(device)
    logits = model(batch)
    assert logits.shape == batch.y.shape == (2,)
    assert logits.device == batch.x.device and logits.isfinite().all()
    F.binary_cross_entropy_with_logits(logits, batch.y.float()).backward()
    for tensor in (batch.x, *model.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
    assert batch.x.grad.abs().sum() > 0
    assert model.classifier.weight.grad.abs().sum() > 0
    grad = model.relation_embedding.weight.grad
    assert grad[:17].abs().sum() > 0 and grad[17:].abs().sum() > 0
    for layer in model.layers:
        assert layer.conv.att.grad.abs().sum() > 0
        assert layer.conv.lin_edge.weight.grad.abs().sum() > 0
        assert layer.norm.weight.grad.abs().sum() > 0


def test_eval_batch_matches_individual_logits_and_ignores_metadata(functions):
    model = GATv2Classifier().eval()
    batch = Batch.from_data_list(functions)
    logits = model(batch)
    assert model(functions[0]).shape == (1,)
    torch.testing.assert_close(logits, torch.cat([model(g) for g in functions]))
    batch.y = 1 - batch.y
    batch.function_id = ["other", "ids"]
    batch.split = ["test", "valid"]
    torch.testing.assert_close(model(batch), logits)
    torch.testing.assert_close(model.predict_proba(batch), logits.sigmoid())
    assert model.arch_config()["input_dim"] == 773


def test_single_incoming_edge_still_uses_relation():
    torch.manual_seed(42)
    model = GATv2Classifier(GNNConfig(input_dim=3, hidden_dim=16, num_relations=3), heads=2).eval()
    data = Data(x=torch.randn(2, 3), edge_index=torch.tensor([[0], [1]]), edge_type=torch.tensor([0]))
    first = model(data)
    data.edge_type = torch.tensor([1])
    assert not torch.allclose(first, model(data))


def test_isolated_node_retains_features_through_residuals():
    model = GATv2Classifier(GNNConfig(input_dim=3, hidden_dim=8, dropout=0.4)).eval()
    data = Data(x=torch.randn(1, 3, requires_grad=True), edge_index=torch.empty(2, 0, dtype=torch.long),
                edge_type=torch.empty(0, dtype=torch.long))
    logits = model(data)
    assert logits.shape == (1,) and logits.isfinite().all()
    logits.sum().backward()
    assert data.x.grad.abs().sum() > 0
    assert model.dropout.p == model.layers[0].conv.dropout == model.layers[0].dropout.p == 0.4


@pytest.mark.parametrize("heads", [0, -1, True, 3, 1.5])
def test_invalid_head_counts(heads):
    with pytest.raises(ValueError, match="heads"):
        GATv2Classifier(GNNConfig(hidden_dim=16), heads=heads)


def test_reject_incompatible_features_and_relations(functions):
    graph = functions[0]
    with pytest.raises(ValueError, match="input_dim"):
        GATv2Classifier(GNNConfig(input_dim=768))(graph)
    with pytest.raises(ValueError, match="edge_type"):
        GATv2Classifier(GNNConfig(num_relations=17))(graph)
    graph.edge_type = graph.edge_type.float()
    with pytest.raises(ValueError, match="int64"):
        GATv2Classifier()(graph)
