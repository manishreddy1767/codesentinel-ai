"""Synthetic R-GCN checks with no dataset, pretrained weights or optimizer."""

import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from backend.ml.embeddings.node_embeddings import NodeEmbeddings
from backend.ml.graphs import RELATION_IDS, REVERSE_RELATION_IDS, EdgeType, GraphRecord, NodeTypeVocabulary
from backend.ml.graphs.extraction import extract_function
from backend.ml.graphs.pyg import to_pyg_data
from backend.ml.models.gnn_config import GNNConfig
from backend.ml.models.rgcn_classifier import RGCNClassifier


@pytest.fixture
def functions():
    records = [
        GraphRecord(function_id=i, split="train", graph=extract_function(code, lang, i, coarsen=True).graph)
        for i, (lang, code) in enumerate([
            ("c", "int f(int x){return x;}"),
            ("cpp", "int g(int x){while(x>0){x--;} return x;}"),
        ])
    ]
    vocab = NodeTypeVocabulary.fit(records)
    graphs = []
    generator = torch.Generator().manual_seed(42)
    for record in records:
        nodes = record.graph.nodes
        counts = torch.tensor([int(n.span is not None) for n in nodes])
        values = torch.randn(len(nodes), 768, generator=generator) * counts[:, None]
        emb = NodeEmbeddings(tuple(n.id for n in nodes), values, counts, torch.zeros_like(counts, dtype=torch.bool), False)
        graphs.append(to_pyg_data(record, emb, vocab, add_reverse=True))
    return graphs


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
])
def test_batched_logits_and_relation_gradients(functions, device):
    batch = Batch.from_data_list(functions).to(device)
    batch.x.requires_grad_()
    model = RGCNClassifier(GNNConfig(hidden_dim=16, num_layers=3, dropout=0)).to(device)
    logits = model(batch)
    assert logits.shape == batch.y.shape == (2,)
    assert logits.device == batch.x.device and logits.isfinite().all()
    F.binary_cross_entropy_with_logits(logits, batch.y.float()).backward()
    for tensor in (batch.x, *model.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
    assert batch.x.grad.abs().sum() > 0 and model.classifier.weight.grad.abs().sum() > 0
    active = torch.bincount(batch.edge_type, minlength=34) > 0
    assert active[RELATION_IDS[EdgeType.DEF_USE]] and active[REVERSE_RELATION_IDS[EdgeType.DEF_USE]]
    for layer in model.layers:
        assert torch.equal(layer.conv.weight.grad.abs().sum((1, 2)) > 0, active)
        assert layer.norm.weight.grad.abs().sum() > 0


def test_eval_pooling_is_graph_local_and_label_independent(functions):
    model = RGCNClassifier(GNNConfig(hidden_dim=16, dropout=0.4)).eval()
    batch = Batch.from_data_list(functions)
    logits = model(batch)
    assert model(functions[0]).shape == (1,)
    torch.testing.assert_close(logits, torch.cat([model(g) for g in functions]))
    batch.y = 1 - batch.y
    batch.function_id = ["other", "ids"]
    batch.split = ["valid", "test"]
    torch.testing.assert_close(model.predict_proba(batch), logits.sigmoid())
    assert model.arch_config()["num_relations"] == 34
    assert model.dropout.p == model.layers[0].dropout.p == 0.4


def test_all_relation_weights_and_explicit_self_loops():
    ids = [*RELATION_IDS.values(), *REVERSE_RELATION_IDS.values()]
    data = Data(x=torch.randn(len(ids), 5), edge_index=torch.arange(len(ids)).repeat(2, 1),
                edge_type=torch.tensor(ids))
    model = RGCNClassifier(GNNConfig(input_dim=5, hidden_dim=12, num_layers=1, dropout=0))
    model(data).sum().backward()
    assert (model.layers[0].conv.weight.grad.abs().sum((1, 2)) > 0).all()


def test_default_input_and_forward_only_configuration(functions):
    data = functions[0]
    assert data.x.shape[1] == 773
    assert RGCNClassifier().eval()(data).shape == (1,)
    with pytest.raises(ValueError, match="edge_type"):
        RGCNClassifier(GNNConfig(num_relations=17))(data)
    with pytest.raises(ValueError, match="input_dim"):
        RGCNClassifier(GNNConfig(input_dim=768))(data)


def test_changing_only_relation_changes_prediction():
    torch.manual_seed(42)
    model = RGCNClassifier(GNNConfig(input_dim=4, hidden_dim=8, num_relations=2)).eval()
    data = Data(x=torch.randn(2, 4), edge_index=torch.tensor([[0], [1]]), edge_type=torch.tensor([0]))
    first = model(data)
    data.edge_type = torch.tensor([1])
    assert not torch.allclose(first, model(data))


def test_residual_carries_isolated_node():
    model = RGCNClassifier(GNNConfig(input_dim=3, hidden_dim=8, num_relations=1)).eval()
    data = Data(x=torch.randn(1, 3, requires_grad=True), edge_index=torch.empty(2, 0, dtype=torch.long),
                edge_type=torch.empty(0, dtype=torch.long))
    logits = model(data)
    assert logits.shape == (1,) and logits.isfinite().all()
    logits.sum().backward()
    assert data.x.grad.abs().sum() > 0


@pytest.mark.parametrize("types", [torch.tensor([-1]), torch.tensor([2]), torch.tensor([1.0]), torch.tensor([0, 1])])
def test_invalid_relation_ids(types):
    model = RGCNClassifier(GNNConfig(input_dim=4, hidden_dim=8, num_relations=2))
    data = Data(x=torch.randn(2, 4), edge_index=torch.tensor([[0], [1]]), edge_type=types)
    with pytest.raises(ValueError, match="edge_type"):
        model(data)
