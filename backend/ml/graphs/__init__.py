"""Public function-graph schema."""

from .coarsening import coarsen_cpg
from .features import NodeFeatures, structural_features
from .pruning import prune_cpg
from .relations import RELATION_IDS, REVERSE_RELATION_IDS, EncodedEdge, encode_edges
from .schema import (
    EdgeType,
    FunctionGraph,
    FunctionId,
    FunctionLabel,
    GraphEdge,
    GraphLimits,
    GraphNode,
    GraphRecord,
    LanguageMetadata,
    NodeId,
    NodeType,
    PruningReport,
    SourceSpan,
    Split,
)
from .shards import ShardedGraphDataset, write_graph_shards
from .vocabulary import NodeTypeVocabulary

__all__ = [
    "RELATION_IDS", "REVERSE_RELATION_IDS", "EncodedEdge", "encode_edges",
    "NodeFeatures", "structural_features",
    "EdgeType", "FunctionGraph", "FunctionLabel", "GraphEdge", "GraphNode", "NodeId", "NodeType", "SourceSpan",
    "GraphLimits", "PruningReport", "coarsen_cpg", "prune_cpg",
    "FunctionId", "Split", "GraphRecord", "LanguageMetadata", "NodeTypeVocabulary",
    "ShardedGraphDataset", "write_graph_shards",
]
