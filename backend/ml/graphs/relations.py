"""Fixed relation IDs for directed function graphs, independent of data splits."""

from types import MappingProxyType
from typing import NamedTuple

from .schema import EdgeType, FunctionGraph


# Published IDs are part of the model input format. Append new pairs without
# renumbering either direction when extending the edge schema.
_PAIRS = {
    EdgeType.AST: (0, 17),
    EdgeType.CFG: (1, 18),
    EdgeType.CFG_TRUE: (2, 19),
    EdgeType.CFG_FALSE: (3, 20),
    EdgeType.CFG_LOOP_BACK: (4, 21),
    EdgeType.CFG_BREAK: (5, 22),
    EdgeType.CFG_CONTINUE: (6, 23),
    EdgeType.CFG_RETURN: (7, 24),
    EdgeType.CFG_THROW: (8, 25),
    EdgeType.CFG_EXCEPTION: (9, 26),
    EdgeType.CFG_CASE: (10, 27),
    EdgeType.CFG_DEFAULT: (11, 28),
    EdgeType.CFG_FALLTHROUGH: (12, 29),
    EdgeType.CFG_GOTO: (13, 30),
    EdgeType.DEF_USE: (14, 31),
    EdgeType.AST_CFG: (15, 32),
    EdgeType.AST_DFG: (16, 33),
}
RELATION_IDS = MappingProxyType({kind: pair[0] for kind, pair in _PAIRS.items()})
REVERSE_RELATION_IDS = MappingProxyType({kind: pair[1] for kind, pair in _PAIRS.items()})


class EncodedEdge(NamedTuple):
    """Endpoints are zero-based positions in graph.nodes and its feature rows."""

    source: int
    target: int
    relation_id: int


def encode_edges(graph: FunctionGraph, *, add_reverse: bool = False) -> tuple[EncodedEdge, ...]:
    """Preserve input order and multiplicity, optionally appending one reverse
    per original edge in the same order, including self-loops.

    Reverse relations exist only in this encoding. The original graph and
    its directed schema (including DEF -> USE) remain unchanged.
    """
    rows = {node.id: i for i, node in enumerate(graph.nodes)}
    forward = tuple(
        EncodedEdge(rows[edge.source], rows[edge.target], RELATION_IDS[edge.type])
        for edge in graph.edges
    )
    if not add_reverse:
        return forward
    return forward + tuple(
        EncodedEdge(rows[edge.target], rows[edge.source], REVERSE_RELATION_IDS[edge.type])
        for edge in graph.edges
    )
