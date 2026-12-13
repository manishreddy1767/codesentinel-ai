"""Function graph validation without a tokenizer, model or dataset."""

import pytest
from pydantic import ValidationError

from backend.ml.graphs import EdgeType, FunctionGraph, FunctionLabel, GraphEdge, GraphNode, NodeType, SourceSpan

SPAN = {"start_byte": 0, "end_byte": 3, "start_line": 1, "end_line": 1}
NODES = [
    {"id": 0, "graph_type": "AST", "type": "identifier", "span": SPAN},
    {"id": 2, "graph_type": "CFG", "type": "IF_CONDITION", "span": SPAN},
    {"id": 3, "graph_type": "CFG", "type": "IF_MERGE"},
    {"id": 5, "graph_type": "DFG", "type": "DEF", "span": SPAN},
    {"id": 7, "graph_type": "DFG", "type": "USE", "span": SPAN},
]


def test_function_graph_round_trip_and_parallel_relations():
    graph = FunctionGraph(target=1, nodes=NODES, edges=[
        {"source": 0, "target": 2, "type": "AST_CFG"},
        {"source": 0, "target": 5, "type": "AST_DFG"},
        {"source": 2, "target": 3, "type": "CFG_TRUE"},
        {"source": 2, "target": 3, "type": "CFG_FALSE"},
        {"source": 5, "target": 7, "type": "DEF_USE"},
    ])
    assert graph.label is FunctionLabel.VULNERABLE
    assert graph.nodes[0].graph_type is NodeType.AST
    assert graph.nodes[2].span is None
    assert graph.edges[-1].type is EdgeType.DEF_USE
    assert FunctionGraph.model_validate_json(graph.model_dump_json()) == graph


def test_isolated_node_and_zero_width_span():
    node = GraphNode(id=17, graph_type="AST", type="identifier", span=dict(SPAN, end_byte=0))
    graph = FunctionGraph(label=0, nodes=[node])
    assert graph.label is FunctionLabel.BENIGN and graph.edges == ()


@pytest.mark.parametrize("change", [
    {"start_byte": -1}, {"end_byte": 1, "start_byte": 2}, {"start_line": 0},
    {"start_line": 3, "end_line": 2}, {"end_byte": 1.5}, {"end_line": None},
])
def test_invalid_spans(change):
    with pytest.raises(ValidationError):
        SourceSpan(**(SPAN | change))


@pytest.mark.parametrize("change", [
    {"id": -1}, {"id": True}, {"id": "2"}, {"type": "  "}, {"graph_type": "OTHER"},
    {"graph_type": "DFG"}, {"span": None}, {"graph_type": "CFG", "span": None},
])
def test_invalid_nodes(change):
    with pytest.raises(ValidationError):
        GraphNode.model_validate(NODES[0] | change)


@pytest.mark.parametrize("label", [-1, 2, "1", False, 0.0, None])
def test_reject_invalid_function_labels(label):
    with pytest.raises(ValidationError):
        FunctionGraph(label=label, nodes=NODES)


def test_empty_or_duplicate_nodes():
    with pytest.raises(ValidationError):
        FunctionGraph(label=0, nodes=[])
    with pytest.raises(ValidationError, match="duplicate"):
        FunctionGraph(label=0, nodes=[*NODES, NODES[0]])


@pytest.mark.parametrize("source,target,kind", [
    (0, 99, "AST"), (99, 0, "AST"), (0, 2, "CFG"), (0, 5, "AST"),
    (7, 5, "DEF_USE"), (2, 0, "AST_CFG"), (0, 3, "AST_DFG"), (2, 3, "UNKNOWN"),
])
def test_invalid_edge_endpoints_and_relations(source, target, kind):
    with pytest.raises(ValidationError):
        FunctionGraph(label=0, nodes=NODES, edges=[GraphEdge(source=source, target=target, type=kind)])
