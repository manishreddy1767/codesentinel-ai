"""Per-node structural features for typed function graphs."""

from collections import Counter, defaultdict, deque
from typing import NamedTuple

from .schema import EdgeType, FunctionGraph, NodeType
from .vocabulary import NodeTypeVocabulary


class NodeFeatures(NamedTuple):
    node_type_id: int
    ast_depth: int
    in_degree: int
    out_degree: int
    span_length: int


def structural_features(
    graph: FunctionGraph, vocabulary: NodeTypeVocabulary
) -> tuple[NodeFeatures, ...]:
    """Return raw integer features in graph.nodes order using a frozen vocabulary.

    Depth counts retained AST edges from each root, including roots left by
    pruning. CFG and DFG events inherit the deepest linked AST depth or zero
    if unanchored. Parallel edges count separately and a self-loop contributes
    one to each degree. Span length is in bytes, zero for synthetic nodes.
    """
    incoming = Counter()
    outgoing = Counter()
    children = defaultdict(list)
    parents = {}
    for edge in graph.edges:
        incoming[edge.target] += 1
        outgoing[edge.source] += 1
        if edge.type == EdgeType.AST:
            if edge.target in parents:
                if parents[edge.target] != edge.source:
                    raise ValueError("AST node has multiple parents")
                continue
            parents[edge.target] = edge.source
            children[edge.source].append(edge.target)

    # Walk the AST forest iteratively so deep trees and sparse IDs are safe.
    ast = [n.id for n in graph.nodes if n.graph_type == NodeType.AST]
    depth = {node_id: 0 for node_id in ast if node_id not in parents}
    queue = deque(depth)
    while queue:
        parent = queue.popleft()
        for child in children.get(parent, ()):
            depth[child] = depth[parent] + 1
            queue.append(child)
    if len(depth) != len(ast):
        raise ValueError("cycle in AST edges")

    for edge in graph.edges:
        if edge.type in (EdgeType.AST_CFG, EdgeType.AST_DFG):
            depth[edge.target] = max(depth.get(edge.target, 0), depth[edge.source])

    return tuple(
        NodeFeatures(
            node_type_id=vocabulary.lookup(node),
            ast_depth=depth.get(node.id, 0),
            in_degree=incoming[node.id],
            out_degree=outgoing[node.id],
            span_length=node.span.end_byte - node.span.start_byte if node.span else 0,
        )
        for node in graph.nodes
    )
