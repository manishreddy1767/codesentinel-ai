"""Statement-level projection of a typed C/C++ function CPG."""

from collections import defaultdict

from .schema import EdgeType, FunctionGraph, GraphEdge, NodeType


# Keep scope boundaries, declarations and control structures even when the
# CFG omits them (e.g. unreachable statements and formal parameters).
_BOUNDARIES = {
    "function_definition", "declaration", "field_declaration", "parameter_declaration",
    "optional_parameter_declaration", "variadic_parameter_declaration", "type_definition",
    "for_range_loop", "else_clause", "catch_clause", "lambda_expression",
}


def coarsen_cpg(graph: FunctionGraph) -> FunctionGraph:
    """Contract AST detail into its nearest retained ancestor.

    Preserve original source spans and node order. Remap IDs densely, keeping
    every CFG and DFG event distinct even when several share a source span.
    AST_CFG and AST_DFG links now originate at statement-level ancestors.
    """
    ast = {node.id: node for node in graph.nodes if node.graph_type == NodeType.AST}
    children = defaultdict(list)
    has_parent = set()
    for edge in graph.edges:
        if edge.type == EdgeType.AST:
            if edge.target in has_parent:
                raise ValueError("AST node has multiple parents")
            has_parent.add(edge.target)
            children[edge.source].append(edge.target)

    # Traverse once, independent of input IDs, span ties and edge order.
    owner = {}
    stack = [(node_id, node_id) for node_id in ast if node_id not in has_parent]
    while stack:
        node_id, ancestor = stack.pop()
        kind = ast[node_id].type
        if kind.endswith("_statement") or kind in _BOUNDARIES:
            ancestor = node_id
        owner[node_id] = ancestor
        stack.extend((child, ancestor) for child in children[node_id])
    if len(owner) != len(ast):
        raise ValueError("cycle in AST edges")

    retained = [node for node in graph.nodes if owner.get(node.id, node.id) == node.id]
    ids = {node.id: i for i, node in enumerate(retained)}
    nodes = [node.model_copy(update={"id": ids[node.id]}) for node in retained]
    edges = []
    for edge in graph.edges:
        source = owner.get(edge.source, edge.source)
        target = owner.get(edge.target, edge.target)
        if edge.type == EdgeType.AST and source == target:
            continue  # collapsed syntax, not a control-flow self-loop
        edges.append(GraphEdge(source=ids[source], target=ids[target], type=edge.type))
    return FunctionGraph(label=graph.label, nodes=nodes, edges=edges)
