"""Statement projection and cross-graph integrity on synthetic functions."""

import json

import pytest

from backend.ml.graphs import EdgeType, FunctionGraph, GraphEdge, NodeType, coarsen_cpg
from backend.ml.graphs.extraction import ExtractedFunction, extract_function, extract_jsonl

CODE = """int f(int n) {
    /* π */ int x = 0;
    if (n) { x = n + 1; } else { x = 2; }
    while (n--) { x++; }
    return x;
}"""


def extract(code, language="c", **kwargs):
    result = extract_function(code, language, 1, **kwargs)
    assert isinstance(result, ExtractedFunction)
    return result.graph


def flow_signature(graph):
    # Compare the entire control/data subgraph independently of compact IDs.
    events = [n for n in graph.nodes if n.graph_type != NodeType.AST]
    index = {n.id: i for i, n in enumerate(events)}
    return (
        [(n.graph_type, n.type, n.span) for n in events],
        [(index[e.source], index[e.target], e.type) for e in graph.edges if e.source in index],
    )


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_projection_preserves_flow_spans_and_statement_tree(language):
    full = extract(CODE, language)
    original = full.model_dump_json()
    graph = coarsen_cpg(full)
    assert full.model_dump_json() == original
    assert graph == extract(CODE, language, coarsen=True) == coarsen_cpg(graph)
    assert graph.label == full.label
    assert len(graph.nodes) < len(full.nodes)
    assert [n.id for n in graph.nodes] == list(range(len(graph.nodes)))
    assert flow_signature(graph) == flow_signature(full)
    ast = [n for n in graph.nodes if n.graph_type == NodeType.AST]
    kinds = {n.type for n in ast}
    assert {"function_definition", "parameter_declaration", "declaration", "if_statement",
            "while_statement", "expression_statement", "return_statement"} <= kinds
    assert not kinds.intersection({"identifier", "binary_expression", "number_literal", ";", "comment"})
    tree = [e for e in graph.edges if e.type == EdgeType.AST]
    assert len(tree) == len(ast) - 1
    assert {e.target for e in tree} == {n.id for n in ast[1:]}
    assert all(e.source != e.target for e in tree)
    assert all(n.span.start_byte <= n.span.end_byte <= len(CODE.encode()) for n in ast)
    declaration = next(n.span for n in ast if n.type == "declaration")
    assert CODE.encode()[declaration.start_byte:declaration.end_byte] == b"int x = 0;"
    assert declaration.start_line == declaration.end_line == 2


def test_statement_anchors_and_same_span_update_events():
    graph = extract(CODE, coarsen=True)
    anchors = {}
    for edge in graph.edges:
        if edge.type in (EdgeType.AST_CFG, EdgeType.AST_DFG):
            source, target = graph.nodes[edge.source], graph.nodes[edge.target]
            assert source.span.start_byte <= target.span.start_byte <= target.span.end_byte <= source.span.end_byte
            anchors[target.id] = source
    for node in graph.nodes:
        if node.graph_type != NodeType.AST and node.span is not None:
            assert node.id in anchors
    condition = next(n for n in graph.nodes if n.type == "IF_CONDITION")
    assert anchors[condition.id].type == "if_statement"
    update = [n for n in graph.nodes if n.graph_type == NodeType.DFG and n.span.start_byte == CODE.encode().index(b"x++")]
    assert {n.type for n in update} == {"DEF", "USE"}
    assert len({anchors[n.id].id for n in update}) == 1
    assert anchors[update[0].id].type == "expression_statement"
    use = next(n for n in update if n.type == "USE")
    assert sum(e.type == EdgeType.DEF_USE and e.target == use.id for e in graph.edges) == 3


def test_control_flow_self_loop_survives_contraction():
    graph = extract("void f(){while(1) {}}", coarsen=True)
    assert any(e.source == e.target and e.type == EdgeType.CFG_LOOP_BACK for e in graph.edges)


def test_noncontiguous_ids_and_out_of_order_ast():
    span = dict(start_byte=0, end_byte=1, start_line=1, end_line=1)
    nodes = [
        dict(id=i, graph_type="AST", type=kind, span=span)
        for i, kind in [(40, "return_statement"), (17, "identifier"), (6, "translation_unit"), (9, "wrapper")]
    ]
    edges = [GraphEdge(source=a, target=b, type="AST") for a, b in [(40, 17), (9, 40), (6, 9)]]
    graph = coarsen_cpg(FunctionGraph(label=0, nodes=nodes, edges=edges))
    assert graph.edges == (GraphEdge(source=1, target=0, type="AST"),)
    for source, target in [(17, 6), (6, 40)]:
        extra = GraphEdge(source=source, target=target, type="AST")
        with pytest.raises(ValueError, match="cycle|multiple parents"):
            coarsen_cpg(FunctionGraph(label=0, nodes=nodes, edges=[*edges, extra]))


def test_offline_projection_round_trip(tmp_path):
    path = tmp_path / "functions.jsonl"
    path.write_text(json.dumps({"idx": 13, "func": CODE, "target": 1}))
    out = tmp_path / "output"
    assert extract_jsonl(path, out, coarsen=True) == {"extracted": 1, "failed": 0}
    row = json.loads((out / "graphs.jsonl").read_text())
    assert row["idx"] == 13
    assert FunctionGraph.model_validate(row["graph"]) == coarsen_cpg(extract(CODE))
