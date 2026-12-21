"""Convert typed function graphs and frozen node embeddings to PyG data."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import torch
from torch_geometric.data import Data

from .features import NodeFeatures, structural_features
from .relations import RELATION_IDS, REVERSE_RELATION_IDS, encode_edges
from .schema import FunctionGraph, GraphRecord
from .vocabulary import NodeTypeVocabulary

if TYPE_CHECKING:
    from backend.ml.embeddings.node_embeddings import NodeEmbeddings


class FunctionData(Data):
    """Keep integer and string IDs distinct even in a mixed PyG batch."""

    # PyG collates based on the first value's type. Store a uniform string
    # representation so an initial integer cannot force all IDs into a tensor.
    @property
    def function_id(self):
        return self["function_id"]

    @function_id.setter
    def function_id(self, value):
        self["function_id"] = value

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key != "function_id":
            return value
        return [json.loads(v) for v in value] if isinstance(value, list) else json.loads(value)

    def __setitem__(self, key, value):
        super().__setitem__(key, json.dumps(value) if key == "function_id" else value)


def validate_pyg_data(data: Data, *, semantic_dim: int, add_reverse: bool = False) -> None:
    """Validate one unbatched function, including bounds on nodes and relations."""
    width = semantic_dim + len(NodeFeatures._fields)
    if (semantic_dim < 0 or data.x.dtype != torch.float32 or data.x.ndim != 2
            or data.x.shape != (data.num_nodes, width) or data.num_nodes < 1
            or not torch.isfinite(data.x).all()):
        raise ValueError(f"expected finite float32 x with shape [N, {width}]")
    if data.edge_index.dtype != torch.long or data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError("expected int64 edge_index with shape [2, E]")
    data.validate(raise_on_error=True)
    relations = len(RELATION_IDS) + (len(REVERSE_RELATION_IDS) if add_reverse else 0)
    if (data.edge_type.dtype != torch.long or data.edge_type.shape != (data.edge_index.size(1),)
            or (data.edge_type < 0).any() or (data.edge_type >= relations).any()):
        raise ValueError(f"expected int64 edge_type with shape [E] and IDs in [0, {relations})")
    if data.y.dtype != torch.long or data.y.shape != (1,) or data.y.item() not in (0, 1):
        raise ValueError("expected binary int64 y with shape [1]")
    for field in ("matched", "truncated_mask"):
        mask = data[field]
        if mask.dtype != torch.bool or mask.shape != (data.num_nodes,):
            raise ValueError(f"expected boolean {field} with shape [N]")
    if data.x[~data.matched, :semantic_dim].count_nonzero():
        raise ValueError("unmatched nodes must have zero semantic features")


def _semantic_inputs(graph, embeddings, semantic_dim):
    n = len(graph.nodes)
    if embeddings.node_ids != tuple(node.id for node in graph.nodes):
        raise ValueError("embedding node IDs must match graph node order")
    values = embeddings.embeddings
    if (values.ndim != 2 or values.size(0) != n or values.size(1) == 0
            or not values.is_floating_point()):
        raise ValueError("expected floating point embeddings with shape [N, D]")
    if semantic_dim is not None and values.size(1) != semantic_dim:
        raise ValueError("embedding width does not match semantic_dim")
    counts = embeddings.token_counts
    if counts.dtype != torch.long or counts.shape != (n,) or (counts < 0).any():
        raise ValueError("expected nonnegative int64 token_counts with shape [N]")
    return values.detach().to(device="cpu", dtype=torch.float32)


def to_pyg_data(
    record: GraphRecord, embeddings: NodeEmbeddings | None, vocabulary: NodeTypeVocabulary,
    *, add_reverse: bool = False, semantic_dim: int | None = None,
) -> FunctionData:
    """Build a CPU graph with one row per node in the original graph order.

    Semantic vectors precede node type ID, AST depth, in-degree, out-degree
    and byte length. Degrees describe the original graph before reverse edges.
    Pass embeddings=None and semantic_dim=0 for a structural-only ablation.
    """
    data = graph_features(record.graph, embeddings, vocabulary, add_reverse=add_reverse, semantic_dim=semantic_dim)
    data.function_id = record.function_id
    data.split = record.split
    return data


def graph_features(
    graph: FunctionGraph, embeddings: NodeEmbeddings | None, vocabulary: NodeTypeVocabulary,
    *, add_reverse: bool = False, semantic_dim: int | None = None,
) -> FunctionData:
    """Shared model inputs without assigning live source to a dataset split."""
    structural = torch.tensor(structural_features(graph, vocabulary), dtype=torch.float32, device="cpu")
    if embeddings is None:
        if semantic_dim != 0:
            raise ValueError("missing embeddings require explicit semantic_dim=0")
        features = structural
        matched = torch.zeros(len(graph.nodes), dtype=torch.bool, device="cpu")
        truncated_mask = torch.zeros_like(matched)
    else:
        values = _semantic_inputs(graph, embeddings, semantic_dim)
        matched = embeddings.matched.cpu()
        truncated_mask = embeddings.truncated_mask.cpu().clone()
        semantic_dim = values.size(1)
        features = torch.cat((values, structural), dim=1)
    edges = encode_edges(graph, add_reverse=add_reverse)
    triples = torch.tensor(edges, dtype=torch.long, device="cpu").reshape(-1, 3)
    data = FunctionData(
        x=features,
        edge_index=triples[:, :2].t().contiguous(),
        edge_type=triples[:, 2].contiguous(),
        y=torch.tensor([int(graph.label)], dtype=torch.long, device="cpu"),
        matched=matched,
        truncated_mask=truncated_mask,
    )
    validate_pyg_data(data, semantic_dim=semantic_dim, add_reverse=add_reverse)
    return data
