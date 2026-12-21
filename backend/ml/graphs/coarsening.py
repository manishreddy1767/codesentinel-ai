"""Statement-level projection of a typed function CPG."""

from collections import defaultdict

from .schema import EdgeType, FunctionGraph, GraphEdge, GraphNode, NodeType

# Keep scope boundaries, declarations and control structures even when the
# CFG omits them (e.g. unreachable statements and formal parameters).
_BOUNDARIES = {
    "function_definition", "declaration", "field_declaration", "parameter_declaration",
    "optional_parameter_declaration", "variadic_parameter_declaration", "type_definition",
    "for_range_loop", "else_clause", "catch_clause", "lambda_expression",
}
_ANCHORS = {EdgeType.AST_CFG, EdgeType.AST_DFG}


def _check_span(source: GraphNode, target: GraphNode, relation: EdgeType) -> None:
    """An AST parent or anchor must cover the full linked source range."""
    outer, inner = source.span, target.span
    if (outer is None or inner is None
            or not (outer.start_byte <= inner.start_byte and inner.end_byte <= outer.end_byte)
            or not (outer.start_line <= inner.start_line and inner.end_line <= outer.end_line)):
        raise ValueError(f"{relation} span mismatch from node {source.id} to {target.id}")


def coarsen_cpg(graph: FunctionGraph, *, preserve_cfg_anchors: bool = False) -> FunctionGraph:
    """Contract AST detail into its nearest retained ancestor.

    Preserve original source spans and node order. Remap IDs densely, keeping
    every CFG and DFG event distinct even when several share a source span.
    AST_CFG and AST_DFG links originate at statement-level ancestors, with
    one link per distinct anchor, event and relation. Flow edges retain
    their original multiplicity and order.
    """
    by_id = {node.id: node for node in graph.nodes}
    ast = {node.id for node in graph.nodes if node.graph_type == NodeType.AST}
    children = defaultdict(list)
    has_parent = set()
    for edge in graph.edges:
        # Check before projection so a wider ancestor cannot hide a bad link.
        if edge.type == EdgeType.AST or edge.type in _ANCHORS:
            _check_span(by_id[edge.source], by_id[edge.target], edge.type)
        if edge.type == EdgeType.AST:
            if edge.target in has_parent:
                raise ValueError("AST node has multiple parents")
            has_parent.add(edge.target)
            children[edge.source].append(edge.target)

    # Traverse once, independent of input IDs, span ties and edge order.
    # Expression-bodied languages may have no *_statement syntax at all.
    anchors_to_keep = {e.source for e in graph.edges if e.type == EdgeType.AST_CFG} if preserve_cfg_anchors else set()
    owner = {}
    stack = [(node_id, node_id) for node_id in ast if node_id not in has_parent]
    while stack:
        node_id, ancestor = stack.pop()
        kind = by_id[node_id].type
        if kind.endswith("_statement") or kind in _BOUNDARIES or node_id in anchors_to_keep:
            ancestor = node_id
        owner[node_id] = ancestor
        stack.extend((child, ancestor) for child in children[node_id])
    if len(owner) != len(ast):
        raise ValueError("cycle in AST edges")

    retained = [node for node in graph.nodes if owner.get(node.id, node.id) == node.id]
    ids = {node.id: i for i, node in enumerate(retained)}
    remap = {old: ids[owner.get(old, old)] for old in by_id}
    nodes = [node.model_copy(update={"id": i}) for i, node in enumerate(retained)]
    edges = []
    anchors = set()
    for edge in graph.edges:
        source, target = remap[edge.source], remap[edge.target]
        if edge.type == EdgeType.AST and source == target:
            continue  # collapsed syntax, not a control-flow self-loop
        if edge.type in _ANCHORS:
            key = (source, target, edge.type)
            if key in anchors:
                continue
            anchors.add(key)
        if edge.type == EdgeType.AST or edge.type in _ANCHORS:
            _check_span(nodes[source], nodes[target], edge.type)
        edges.append(GraphEdge(source=source, target=target, type=edge.type))
    # Revalidate endpoint existence, graph families and DEF -> USE direction.
    return FunctionGraph(label=graph.label, nodes=nodes, edges=edges)
