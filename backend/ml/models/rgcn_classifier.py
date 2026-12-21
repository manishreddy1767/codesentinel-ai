"""Relational graph convolution for binary classification of function CPGs."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv

from .gnn_config import GNNConfig
from .graph_pooling import build_graph_pool


class _ResidualRelationalConv(nn.Module):
    def __init__(self, config: GNNConfig):
        super().__init__()
        width = config.hidden_dim
        # The residual supplies the self contribution. Explicit typed loops
        # remain ordinary messages with their own relation weights.
        self.conv = RGCNConv(width, width, config.num_relations, aggr="mean",
                             root_weight=False, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, edge_index, edge_type):
        update = self.conv(x, edge_index, edge_type)
        return self.norm(x + self.dropout(F.gelu(update)))


_DEFAULT_CONFIG = GNNConfig()


class RGCNClassifier(nn.Module):
    """One raw logit per PyG function graph, suitable for BCEWithLogitsLoss."""

    def __init__(self, config: GNNConfig = _DEFAULT_CONFIG):
        super().__init__()
        if config.hidden_dim < 2:
            raise ValueError("hidden_dim must be at least 2 for LayerNorm")
        self.config = config
        self.projection = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim)
        )
        self.layers = nn.ModuleList(_ResidualRelationalConv(config) for _ in range(config.num_layers))
        self.pool = build_graph_pool(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim, 1)

    def arch_config(self) -> dict:
        return {"architecture": type(self).__name__, **self.config.model_dump()}

    def encode_graphs(self, data: Data) -> torch.Tensor:
        """Use the existing edge IDs directly, without adding or reversing edges."""
        x, edges, relations = data.x, data.edge_index, data.edge_type
        if x.ndim != 2 or not x.size(0) or x.size(1) != self.config.input_dim:
            raise ValueError(f"expected nonempty x with input_dim={self.config.input_dim}")
        if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
            raise ValueError("expected int64 edge_index shaped [2, E]")
        if relations.dtype != torch.long or relations.shape != (edges.size(1),):
            raise ValueError("expected one int64 edge_type per edge")
        if ((relations < 0) | (relations >= self.config.num_relations)).any():
            raise ValueError("edge_type outside configured relation vocabulary")

        x = self.projection(x)
        for layer in self.layers:
            x = layer(x, edges, relations)
        return self.pool(x, index=data.batch)

    def forward(self, data: Data) -> torch.Tensor:
        pooled = self.encode_graphs(data)
        return self.classifier(self.dropout(pooled)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, data: Data) -> torch.Tensor:
        """Use in eval mode for deterministic probabilities."""
        return self(data).sigmoid()
