"""Deterministic per-function CPG budgets, applied after optional coarsening."""

from collections import defaultdict, deque
from itertools import zip_longest

from .schema import EdgeType, FunctionGraph, GraphEdge, GraphLimits, NodeType, PruningReport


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
        for edge in sorted(outgoing[current], key=_rank):
            if edge.target not in previous:
                previous[edge.target] = edge
                queue.append(edge.target)
    return []


def _rank(edge):
    return _priority(edge), edge.source, edge.target, edge.type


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


def _remaining_edges(edges, selected, chosen, available):
    """Keep at most two budgets of unique candidates, even for dense DEF_USE."""
    if not available:
        return []
    candidates = set()
    for edge in edges:
        if edge.source in selected and edge.target in selected and edge not in chosen:
            candidates.add(edge)
            if len(candidates) >= 2 * available:
                candidates = set(sorted(candidates, key=_rank)[:available])
    return sorted(candidates, key=_rank)[:available]


_DEFAULT_LIMITS = GraphLimits()


def prune_cpg(graph: FunctionGraph, limits: GraphLimits = _DEFAULT_LIMITS) -> tuple[FunctionGraph, PruningReport]:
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
    edges = graph.edges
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
        path = _exit_path(entries[0], set(exits), edges) if exits and limits.max_edges else []
        if not path and limits.max_edges:
            # A non-returning function can still have a reachable CFG.
            first = min((e for e in edges if e.source == entries[0] and e.type.startswith("CFG")),
                        key=_rank, default=None)
            if first is not None:
                path = [first]
        if len(path) >= limits.max_nodes or len(path) > limits.max_edges:
            # An oversized path cannot be reconnected without inventing flow.
            # Keep a prefix and leave space for the exit and other relations.
            prefix = min(limits.max_nodes // 2, (limits.max_edges + 1) // 2)
            path = path[:prefix]
        for edge in path:
            keep(edge)

    if exits and len(selected) < limits.max_nodes:
        selected.add(exits[0])

    # Retain one candidate per relation and per endpoint, not a sorted
    # copy of the full edge set. Prefer links into the selected CFG path.
    representatives, outgoing, incoming = {}, {}, {}
    for edge in edges:
        if len(chosen) == limits.max_edges:
            break
        cost = len({edge.source, edge.target} - selected)
        if len(selected) + cost > limits.max_nodes:
            continue
        rank = (cost, _rank(edge))
        for table, key in ((representatives, edge.type), (outgoing, edge.source), (incoming, edge.target)):
            if key not in table or rank < table[key][0]:
                table[key] = (rank, edge)

    represented = {edge.type for edge in chosen}
    for _, edge in sorted(representatives.values(), key=lambda item: _rank(item[1])):
        if edge.type not in represented:
            keep(edge)

    if roots and len(selected) < limits.max_nodes:
        selected.add(roots[0])

    # Alternate sources and targets so one high-degree node does not
    # consume every remaining slot in a dense data-flow subgraph.
    for pair in zip_longest(sorted(outgoing.values()), sorted(incoming.values())):
        if len(chosen) == limits.max_edges or len(selected) == limits.max_nodes:
            break
        for candidate in pair:
            if candidate is not None:
                keep(candidate[1])

    # Fill unused node slots, including isolated nodes in edge-limited graphs.
    for node in nodes:
        if len(selected) == limits.max_nodes:
            break
        selected.add(node.id)

    ids = {old: new for new, old in enumerate(sorted(selected))}
    chosen.update(_remaining_edges(edges, selected, chosen, limits.max_edges - len(chosen)))
    result = FunctionGraph(
        label=graph.label,
        nodes=[node.model_copy(update={"id": ids[node.id]}) for node in nodes if node.id in ids],
        edges=[
            GraphEdge(source=ids[e.source], target=ids[e.target], type=e.type)
            for e in sorted(chosen, key=_rank)
        ],
    )
    return result, report(result)
