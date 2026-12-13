"""Synthetic PyG smoke tests on CPU and, when available, CUDA."""

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, RGCNConv


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def batch(request):
    # Two incoming edges per node so attention can vary with edge features.
    graphs = []
    for size in (3, 5):
        nodes = torch.arange(size)
        edges = torch.stack((nodes.repeat(2), torch.cat(((nodes + 1) % size, (nodes - 1) % size))))
        graphs.append(Data(
            x=torch.arange(size * 4, dtype=torch.float32).reshape(size, 4) / 10,
            edge_index=edges,
            edge_type=torch.arange(2 * size) % 3,
        ))
    result = next(iter(DataLoader(graphs, batch_size=2))).to(request.param)
    assert result.x.device.type == request.param
    return result


def test_pyg_batch(batch):
    assert batch.validate()
    assert batch.ptr.tolist() == [0, 3, 8]
    assert batch.num_edges == 16
    assert batch.edge_index.device == batch.edge_type.device == batch.x.device
    src, dst = batch.edge_index
    assert torch.equal(batch.batch[src], batch.batch[dst])
    assert [graph.num_edges for graph in batch.to_data_list()] == [6, 10]


def _check_gradients(layer, x, output):
    assert output.shape == (8, 6)
    assert output.device == x.device
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    for tensor in (x, *layer.parameters()):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_gatv2_typed_edges(batch):
    x = batch.x.requires_grad_()
    attrs = torch.nn.functional.one_hot(batch.edge_type, num_classes=3).float().requires_grad_()
    layer = GATv2Conv(4, 3, heads=2, edge_dim=3, add_self_loops=False).to(x.device)
    _check_gradients(layer, x, layer(x, batch.edge_index, edge_attr=attrs))
    assert attrs.grad is not None and torch.isfinite(attrs.grad).all()


def test_rgcn_relations(batch):
    x = batch.x.requires_grad_()
    layer = RGCNConv(4, 6, num_relations=3).to(x.device)
    _check_gradients(layer, x, layer(x, batch.edge_index, batch.edge_type))
    assert (layer.weight.grad.abs().sum(dim=(1, 2)) > 0).all()
