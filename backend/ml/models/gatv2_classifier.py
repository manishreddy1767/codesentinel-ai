"""Edge-aware binary function classification over PyG code property graphs."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import scatter

from .gnn_config import GNNConfig
from .graph_pooling import build_graph_pool


class _ResidualAttention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.conv = GATv2Conv(
            width, width // heads, heads=heads, concat=True, edge_dim=width,
            dropout=dropout, add_self_loops=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, edge_index, edge_attr):
        update = self.conv(x, edge_index, edge_attr=edge_attr)
        return self.norm(x + self.dropout(F.gelu(update)))


_DEFAULT_CONFIG = GNNConfig()


class GATv2Classifier(nn.Module):
    """Return one raw logit per graph for BCEWithLogitsLoss.

    The configured hidden width is shared across concatenated attention heads.
    Self-information travels through residuals, preserving the original typed
    edges, including any explicit loop-back edges, without adding new ones.
    """

    def __init__(self, config: GNNConfig = _DEFAULT_CONFIG, *, heads: int = 4):
        super().__init__()
        width = config.hidden_dim
        if type(heads) is not int or heads < 1 or width % heads:
            raise ValueError("heads must be a positive integer dividing hidden_dim")
        if width < 2:
            raise ValueError("hidden_dim must be at least 2 for LayerNorm")
        self.config = config
        self.heads = heads
        self.projection = nn.Sequential(nn.Linear(config.input_dim, width), nn.LayerNorm(width))
        self.relation_embedding = nn.Embedding(config.num_relations, width)
        self.layers = nn.ModuleList(
            _ResidualAttention(width, heads, config.dropout) for _ in range(config.num_layers)
        )
        self.pool = build_graph_pool(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(width, 1)

    def arch_config(self) -> dict:
        return {"architecture": type(self).__name__, "heads": self.heads, **self.config.model_dump()}

    def encode_graphs(self, data: Data) -> torch.Tensor:
        """Accept a single Data or a Batch. Only x, edges and batch membership are used."""
        x, edges, relations = data.x, data.edge_index, data.edge_type
        if x.ndim != 2 or not x.size(0) or x.size(1) != self.config.input_dim:
            raise ValueError(f"expected nonempty x with input_dim={self.config.input_dim}")
        if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
            raise ValueError("expected int64 edge_index shaped [2, E]")
        if relations.dtype != torch.long or relations.shape != (edges.size(1),):
            raise ValueError("expected one int64 edge_type per edge")
        if ((relations < 0) | (relations >= self.config.num_relations)).any():
            raise ValueError("edge_type outside configured relation vocabulary")

        attr = self.relation_embedding(relations)
        # With one incoming edge the attention softmax is always one. Include
        # its relation in the node state as well so it can affect the logit.
        context = scatter(attr, edges[1], dim=0, dim_size=x.size(0), reduce="mean")
        x = self.projection(x) + context
        for layer in self.layers:
            x = layer(x, edges, attr)
        return self.pool(x, index=data.batch)

    def forward(self, data: Data) -> torch.Tensor:
        pooled = self.encode_graphs(data)
        return self.classifier(self.dropout(pooled)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, data: Data) -> torch.Tensor:
        """Use in eval mode for deterministic probabilities."""
        return self(data).sigmoid()
