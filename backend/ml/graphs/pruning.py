"""Deterministic per-function CPG budgets, applied after optional coarsening."""

from collections import defaultdict, deque

from pydantic import BaseModel, ConfigDict, Field, computed_field

from .schema import EdgeType, FunctionGraph, GraphEdge, NodeType


class GraphLimits(BaseModel):
    """Conservative starting limits for small GPU batches, not a VRAM guarantee."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    max_nodes: int = Field(default=512, ge=1)
    max_edges: int = Field(default=2048, ge=0)


class PruningReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    limits: GraphLimits
    original_nodes: int
    original_edges: int
    kept_nodes: int
    kept_edges: int

    @computed_field
    @property
    def truncated(self) -> bool:
        return self.original_nodes != self.kept_nodes or self.original_edges != self.kept_edges


def _exit_path(entry, exits, edges):
    """Return a shortest directed entry-to-exit CFG path, if one exists."""
    outgoing = defaultdict(list)
    for edge in edges:
        if edge.type.startswith("CFG"):
            outgoing[edge.source].append(edge)
    queue = deque([entry])
    previous = {entry: None}
    while queue:
        current = queue.popleft()
        if current in exits:
            path = []
            while current != entry:
                edge = previous[current]
                path.append(edge)
                current = edge.source
            return path[::-1]
        for edge in outgoing[current]:
            if edge.target not in previous:
                previous[edge.target] = edge
                queue.append(edge.target)
    return []


def _priority(edge):
    if edge.type == EdgeType.DEF_USE:
        return 0
    if edge.type == EdgeType.CFG:
        return 2
    if edge.type.startswith("CFG"):
        return 1
    if edge.type == EdgeType.AST:
        return 4
    return 3


def prune_cpg(graph: FunctionGraph, limits: GraphLimits = GraphLimits()) -> tuple[FunctionGraph, PruningReport]:
    """Keep original relations only, with dense IDs after pruning.

    Prefer one complete CFG path, then representative relation types before
    repeated edges. Select both endpoints together, never splice across gaps.
    Preserve the input exactly when it fits. Reports count the graph supplied
    here, so optional statement coarsening is separate from truncation.
    """
    def report(result):
        return PruningReport(
            limits=limits, original_nodes=len(graph.nodes), original_edges=len(graph.edges),
            kept_nodes=len(result.nodes), kept_edges=len(result.edges),
        )

    if len(graph.nodes) <= limits.max_nodes and len(graph.edges) <= limits.max_edges:
        return graph, report(graph)

    nodes = sorted(graph.nodes, key=lambda node: node.id)
    edges = sorted(set(graph.edges), key=lambda edge: (_priority(edge), edge.source, edge.target, edge.type))
    entries = [n.id for n in nodes if n.graph_type == NodeType.CFG and n.type == "FUNCTION_ENTRY"]
    exits = [n.id for n in nodes if n.graph_type == NodeType.CFG and n.type == "FUNCTION_EXIT"]
    children = {e.target for e in edges if e.type == EdgeType.AST}
    roots = [n.id for n in nodes if n.graph_type == NodeType.AST and n.id not in children]
    selected = set()
    chosen = set()

    def keep(edge):
        endpoints = {edge.source, edge.target}
        if len(chosen) < limits.max_edges and len(selected) + len(endpoints - selected) <= limits.max_nodes:
            selected.update(endpoints)
            chosen.add(edge)

    if entries:
        selected.add(entries[0])
        path = _exit_path(entries[0], set(exits), edges)
        if len(path) >= limits.max_nodes or len(path) > limits.max_edges:
            # An oversized path cannot be reconnected without inventing flow.
            # Keep a prefix and leave space for the exit and other relations.
            prefix = min((limits.max_nodes - 1) // 2, (limits.max_edges + 1) // 2)
            path = path[:prefix]
        for edge in path:
            keep(edge)

    for anchor in exits[:1] + roots[:1]:
        if len(selected) < limits.max_nodes:
            selected.add(anchor)

    # Give scarce relation types a chance even with thousands of syntax edges.
    represented = {edge.type for edge in chosen}
    for edge in edges:
        if edge.type not in represented:
            keep(edge)
            if edge in chosen:
                represented.add(edge.type)
    for edge in edges:
        if len(chosen) == limits.max_edges:
            break
        keep(edge)

    # Fill unused node slots, including isolated nodes in edge-limited graphs.
    for node in nodes:
        if len(selected) == limits.max_nodes:
            break
        selected.add(node.id)

    ids = {old: new for new, old in enumerate(sorted(selected))}
    result = FunctionGraph(
        label=graph.label,
        nodes=[node.model_copy(update={"id": ids[node.id]}) for node in nodes if node.id in ids],
        edges=[
            GraphEdge(source=ids[e.source], target=ids[e.target], type=e.type)
            for e in edges if e in chosen
        ],
    )
    return result, report(result)
