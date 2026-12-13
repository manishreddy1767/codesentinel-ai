"""Public function-graph schema."""

from .coarsening import coarsen_cpg
from .pruning import GraphLimits, PruningReport, prune_cpg
from .schema import EdgeType, FunctionGraph, FunctionLabel, GraphEdge, GraphNode, NodeId, NodeType, SourceSpan
from .shards import GraphRecord, ShardedGraphDataset, write_graph_shards

__all__ = [
    "EdgeType", "FunctionGraph", "FunctionLabel", "GraphEdge", "GraphNode", "NodeId", "NodeType", "SourceSpan",
    "GraphLimits", "PruningReport", "coarsen_cpg", "prune_cpg",
    "GraphRecord", "ShardedGraphDataset", "write_graph_shards",
]
