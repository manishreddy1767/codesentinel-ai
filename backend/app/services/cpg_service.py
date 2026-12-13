from bisect import bisect_left

from app.services.ast_service import build_ast_graph
from app.services.cfg_service import build_cfg
from app.services.dfg_service import build_dfg


def _containing_spans(ast_by_span, missing):
    """Resolve non-exact CFG spans in one sweep, preserving AST preorder ties."""
    if not missing:
        return {}

    # Sweep by decreasing end byte. Every inserted AST span already covers
    # the query's right boundary. A Fenwick tree finds the shortest span
    # starting at or before its left boundary in O(log Q) per update/query.
    starts = sorted({start for start, _ in missing})
    tree = [None] * (len(starts) + 1)
    candidates = sorted(
        ((end, start, order) for order, (start, end) in enumerate(ast_by_span)
         if start is not None and end is not None),
    )
    matches = {}
    for left, right in sorted(missing, key=lambda span: span[1], reverse=True):
        while candidates and candidates[-1][0] >= right:
            end, start, order = candidates.pop()
            rank = (end - start, order, start, end)
            i = bisect_left(starts, start) + 1
            while i < len(tree):
                if tree[i] is None or rank < tree[i]:
                    tree[i] = rank
                i += i & -i

        best = None
        i = bisect_left(starts, left) + 1
        while i:
            if tree[i] is not None and (best is None or tree[i] < best):
                best = tree[i]
            i -= i & -i
        if best is not None:
            matches[left, right] = ast_by_span[best[2], best[3]]
    return matches


def build_cpg(root_node):
    """
    Builds a Code Property Graph (CPG).

    Combines:

    - AST
    - CFG
    - DFG

    Cross-graph edges are created using precise
    Tree-sitter source byte ranges.
    """

    # ----------------------------------------------
    # Build graphs
    # ----------------------------------------------

    ast_graph = build_ast_graph(
        root_node
    )

    cfg_graph = build_cfg(
        root_node
    )

    dfg_graph = build_dfg(root_node, cfg=cfg_graph)

    ast_nodes = ast_graph["nodes"]
    ast_edges = ast_graph["edges"]

    cfg_nodes = cfg_graph["nodes"]
    cfg_edges = cfg_graph["edges"]

    dfg_nodes = dfg_graph["nodes"]
    dfg_edges = dfg_graph["edges"]

    # ----------------------------------------------
    # Final graph
    # ----------------------------------------------

    nodes = []
    edges = []

    # ==============================================
    # ADD AST
    # ==============================================

    for node in ast_nodes:

        combined_node = node.copy()

        combined_node[
            "graph_type"
        ] = "AST"

        nodes.append(
            combined_node
        )

    for edge in ast_edges:

        combined_edge = edge.copy()

        combined_edge[
            "graph_type"
        ] = "AST"

        edges.append(
            combined_edge
        )

    # ==============================================
    # ADD CFG
    # ==============================================

    cfg_offset = len(
        ast_nodes
    )

    for node in cfg_nodes:

        combined_node = node.copy()

        combined_node["id"] = (
            node["id"]
            + cfg_offset
        )

        combined_node[
            "graph_type"
        ] = "CFG"

        nodes.append(
            combined_node
        )

    for edge in cfg_edges:

        combined_edge = edge.copy()

        combined_edge["source"] = (
            edge["source"]
            + cfg_offset
        )

        combined_edge["target"] = (
            edge["target"]
            + cfg_offset
        )

        combined_edge[
            "graph_type"
        ] = "CFG"

        edges.append(
            combined_edge
        )

    # ==============================================
    # ADD DFG
    # ==============================================

    dfg_offset = (
        len(ast_nodes)
        + len(cfg_nodes)
    )

    for node in dfg_nodes:

        combined_node = node.copy()

        combined_node["id"] = (
            node["id"]
            + dfg_offset
        )

        combined_node[
            "graph_type"
        ] = "DFG"

        nodes.append(
            combined_node
        )

    for edge in dfg_edges:

        combined_edge = edge.copy()

        combined_edge["source"] = (
            edge["source"]
            + dfg_offset
        )

        combined_edge["target"] = (
            edge["target"]
            + dfg_offset
        )

        combined_edge[
            "graph_type"
        ] = "DFG"

        edges.append(
            combined_edge
        )

    # ==============================================
    # AST -> CFG CONNECTIONS
    # ==============================================

    ast_cfg_edges = []

    # Span indexes. Linking used to scan every AST node for every CFG and
    # DFG node, which made analysis quadratic: a 109 KB C file took ~140 s.
    # setdefault keeps the first node in pre-order, i.e. the outermost node
    # with that exact span, which is what the linear scan's `break` chose.
    ast_by_span = {}
    identifier_by_span = {}

    for ast_node in ast_nodes:

        span = (
            ast_node.get("start_byte"),
            ast_node.get("end_byte"),
        )

        ast_by_span.setdefault(span, ast_node)

        if ast_node.get("type") == "identifier":
            identifier_by_span.setdefault(span, ast_node)

    missing = {
        (node["start_byte"], node["end_byte"])
        for node in cfg_nodes
        if node.get("start_byte") is not None and node.get("end_byte") is not None
        and (node["start_byte"], node["end_byte"]) not in ast_by_span
    }
    ast_by_span.update(_containing_spans(ast_by_span, missing))

    for cfg_node in cfg_nodes:

        cfg_start = cfg_node.get(
            "start_byte"
        )

        cfg_end = cfg_node.get(
            "end_byte"
        )

        # Skip synthetic nodes
        #
        # FUNCTION_EXIT
        # IF_MERGE
        # WHILE_EXIT
        # FOR_EXIT

        if (
            cfg_start is None
            or cfg_end is None
        ):

            continue

        best_ast_node = ast_by_span.get(
            (cfg_start, cfg_end)
        )

        # ------------------------------------------
        # Create exactly ONE AST_CFG edge
        # ------------------------------------------

        if best_ast_node is not None:

            ast_cfg_edges.append(
                {
                    "source": best_ast_node[
                        "id"
                    ],
                    "target": (
                        cfg_node["id"]
                        + cfg_offset
                    ),
                    "type": "AST_CFG",
                    "graph_type": "CPG",
                }
            )

    edges.extend(
        ast_cfg_edges
    )

    # ==============================================
    # AST -> DFG CONNECTIONS
    # ==============================================

    ast_dfg_edges = []

    for dfg_node in dfg_nodes:

        dfg_start = dfg_node.get(
            "start_byte"
        )

        dfg_end = dfg_node.get(
            "end_byte"
        )

        variable = dfg_node.get(
            "variable",
            ""
        )

        if (
            dfg_start is None
            or dfg_end is None
        ):

            continue

        best_ast_node = None

        # ------------------------------------------
        # Exact identifier span match
        # ------------------------------------------

        candidate = identifier_by_span.get(
            (dfg_start, dfg_end)
        )

        if (
            candidate is not None
            and candidate.get("text") == variable
        ):
            best_ast_node = candidate

        # ------------------------------------------
        # Create exactly ONE AST_DFG edge
        # ------------------------------------------

        if best_ast_node is not None:

            ast_dfg_edges.append(
                {
                    "source": best_ast_node[
                        "id"
                    ],
                    "target": (
                        dfg_node["id"]
                        + dfg_offset
                    ),
                    "type": "AST_DFG",
                    "graph_type": "CPG",
                }
            )

    edges.extend(
        ast_dfg_edges
    )

    # ==============================================
    # METADATA
    # ==============================================

    metadata = {
        "ast_nodes": len(
            ast_nodes
        ),

        "ast_edges": len(
            ast_edges
        ),

        "cfg_nodes": len(
            cfg_nodes
        ),

        "cfg_edges": len(
            cfg_edges
        ),

        "dfg_nodes": len(
            dfg_nodes
        ),

        "dfg_edges": len(
            dfg_edges
        ),

        "ast_cfg_edges": len(
            ast_cfg_edges
        ),

        "ast_dfg_edges": len(
            ast_dfg_edges
        ),

        "total_nodes": len(
            nodes
        ),

        "total_edges": len(
            edges
        ),
    }

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": metadata,
    }
