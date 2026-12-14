"""Graph-local reductions and classifier readout on synthetic PyG batches."""

import pytest
import torch
from torch_geometric.data import Batch, Data

from backend.ml.models.gatv2_classifier import GATv2Classifier
from backend.ml.models.gnn_config import GNNConfig
from backend.ml.models.graph_pooling import build_graph_pool
from backend.ml.models.rgcn_classifier import RGCNClassifier


@pytest.mark.parametrize("mode", ["mean", "max", "attention"])
def test_pool_matches_per_graph_reference(mode):
    pool = build_graph_pool(GNNConfig(hidden_dim=2, pooling=mode))
    # Interleave the graphs to ensure membership, not row position, determines pooling.
    x = torch.tensor([[-4., -2.], [100., 7.], [-1., -5.], [2., 6.], [0., 1.], [1., 4.]])
    groups = torch.tensor([0, 1, 0, 2, 2, 2])
    if mode == "attention":
        with torch.no_grad():
            pool.gate_nn.weight.copy_(torch.tensor([[1., 0.]]))
    expected = []
    for i in range(3):
        part = x[groups == i]
        if mode == "attention":
            expected.append(part[:, 0].softmax(0) @ part)
        elif mode == "max":
            expected.append(part.amax(0))
        else:
            expected.append(part.mean(0))
    torch.testing.assert_close(pool(x, index=groups), torch.stack(expected))
    torch.testing.assert_close(pool(x[groups == 0]), expected[0].unsqueeze(0))


def _graph(size, generator):
    src = torch.arange(size - 1)
    return Data(x=torch.randn(size, 6, generator=generator),
                edge_index=torch.stack([src, src + 1]), edge_type=src % 3)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
])
@pytest.mark.parametrize("classifier", [GATv2Classifier, RGCNClassifier])
@pytest.mark.parametrize("mode", ["mean", "max", "attention"])
def test_variable_size_batch_matches_single_graphs_and_backpropagates(classifier, mode, device):
    cfg = GNNConfig(input_dim=6, hidden_dim=12, num_relations=3, pooling=mode)
    model = classifier(cfg).to(device).eval()
    assert model.arch_config()["pooling"] == mode
    generator = torch.Generator().manual_seed(42)
    graphs = [_graph(n, generator).to(device) for n in (1, 5, 2, 9)]
    batch = Batch.from_data_list(graphs)
    batch.x.requires_grad_()
    logits = model(batch)
    assert logits.shape == (4,)
    with torch.no_grad():
        singles = torch.cat([model(g) for g in graphs])
        torch.testing.assert_close(logits, singles, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model(Batch.from_data_list(graphs[::-1])), singles.flip(0),
                                   atol=1e-5, rtol=1e-5)
    logits.sum().backward()
    assert batch.x.grad.isfinite().all()
    for i in range(len(graphs)):
        assert batch.x.grad[batch.batch == i].abs().sum() > 0
    if mode == "attention":
        grad = model.pool.gate_nn.weight.grad
        assert grad.isfinite().all() and grad.abs().sum() > 0


def test_pooling_configuration(monkeypatch):
    assert GNNConfig().pooling == "mean"
    monkeypatch.setenv("CODESENTINEL_GNN_POOLING", "attention")
    config = GNNConfig.from_env()
    assert config.pooling == "attention"
    assert GNNConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValueError, match="pooling"):
        GNNConfig(pooling="sum")
