"""Graph-level readout shared by the typed PyG classifiers."""

from torch import nn
from torch_geometric.nn.aggr import Aggregation, AttentionalAggregation, MaxAggregation, MeanAggregation

from .gnn_config import GNNConfig


def build_graph_pool(config: GNNConfig) -> Aggregation:
    """Reduce [nodes, hidden] to [graphs, hidden] using PyG batch indices."""
    if config.pooling == "mean":
        return MeanAggregation()
    if config.pooling == "max":
        return MaxAggregation()
    if config.pooling == "attention":
        # Softmax is grouped by graph. A constant score bias cancels out.
        return AttentionalAggregation(gate_nn=nn.Linear(config.hidden_dim, 1, bias=False))
    raise ValueError(f"unsupported graph pooling: {config.pooling}")
