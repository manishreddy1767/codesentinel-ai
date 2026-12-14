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


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_and_goto_keep_flow_and_label_anchors(language):
    code = """int f(int n) {
        switch (n) {
            case 1: n++;
            case 2: goto done;
            default: break;
        }
        done: return n;
    }"""
    full = extract(code, language)
    graph = coarsen_cpg(full)
    assert flow_signature(graph) == flow_signature(full)
    assert {EdgeType.CFG_GOTO, EdgeType.CFG_CASE, EdgeType.CFG_DEFAULT,
            EdgeType.CFG_FALLTHROUGH, EdgeType.CFG_BREAK} <= {e.type for e in graph.edges}
    anchors = {(graph.nodes[e.target].type, graph.nodes[e.source].type)
               for e in graph.edges if e.type == EdgeType.AST_CFG}
    assert {("CASE", "case_statement"), ("DEFAULT", "case_statement"),
            ("GOTO", "goto_statement"), ("LABEL", "labeled_statement")} <= anchors


def test_collapsed_anchors_are_unique_but_parallel_flow_survives():
    span = dict(start_byte=1, end_byte=5, start_line=1, end_line=1)
    nodes = [
        dict(id=i, graph_type=family, type=kind, span=span)
        for i, family, kind in [(41, "AST", "if_statement"), (7, "AST", "identifier"),
                                (2, "CFG", "IF_CONDITION"), (19, "DFG", "USE")]
    ]
    edges = [(41, 7, "AST"), (41, 2, "AST_CFG"), (7, 2, "AST_CFG"),
             (7, 19, "AST_DFG"), (41, 19, "AST_DFG"), (2, 2, "CFG_TRUE"), (2, 2, "CFG_FALSE")]
    graph = coarsen_cpg(FunctionGraph(label=0, nodes=nodes, edges=[
        GraphEdge(source=a, target=b, type=t) for a, b, t in edges
    ]))
    assert [(e.source, e.target, e.type) for e in graph.edges] == [
        (0, 1, "AST_CFG"), (0, 2, "AST_DFG"), (1, 1, "CFG_TRUE"), (1, 1, "CFG_FALSE"),
    ]
    assert coarsen_cpg(graph) == graph


@pytest.mark.parametrize("family,kind,relation", [
    ("AST", "identifier", "AST"), ("CFG", "IF_CONDITION", "AST_CFG"), ("DFG", "USE", "AST_DFG"),
])
@pytest.mark.parametrize("change", [{"start_byte": 0}, {"end_byte": 6}, {"end_line": 3}])
def test_reject_out_of_span_links_before_contraction(family, kind, relation, change):
    span = dict(start_byte=1, end_byte=5, start_line=1, end_line=2)
    graph = FunctionGraph(label=1, nodes=[
        dict(id=8, graph_type="AST", type="return_statement", span=span),
        dict(id=4, graph_type=family, type=kind, span=span | change),
    ], edges=[GraphEdge(source=8, target=4, type=relation)])
    with pytest.raises(ValueError, match="span"):
        coarsen_cpg(graph)


@pytest.mark.parametrize("synthetic", [False, True])
def test_wider_statement_cannot_hide_invalid_anchor(synthetic):
    span = dict(start_byte=0, end_byte=20, start_line=1, end_line=1)
    graph = FunctionGraph(label=1, nodes=[
        dict(id=10, graph_type="AST", type="if_statement", span=span),
        dict(id=11, graph_type="AST", type="identifier", span=dict(span, end_byte=2)),
        dict(id=12, graph_type="CFG", type="IF_MERGE" if synthetic else "IF_CONDITION",
             span=None if synthetic else dict(span, start_byte=4)),
    ], edges=[
        GraphEdge(source=10, target=11, type="AST"),
        GraphEdge(source=11, target=12, type="AST_CFG"),
    ])
    with pytest.raises(ValueError, match="AST_CFG span mismatch"):
        coarsen_cpg(graph)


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
