"""Synthetic structural feature checks. No datasets or trained models."""

import pytest

from backend.ml.graphs import (
    FunctionGraph,
    GraphRecord,
    NodeFeatures,
    NodeTypeVocabulary,
    structural_features,
)


def node(i, family, kind, start=0, end=12):
    span = None if start is None else dict(start_byte=start, end_byte=end, start_line=1, end_line=1)
    return dict(id=i, graph_type=family, type=kind, span=span)


def graph(nodes, edges, label=0):
    return FunctionGraph(label=label, nodes=nodes, edges=[
        dict(source=a, target=b, type=t) for a, b, t in edges
    ])


def fit(g):
    return NodeTypeVocabulary.fit([GraphRecord(function_id="synthetic", split="train", graph=g)])


@pytest.fixture
def sample():
    return graph([
        node(30, "AST", "identifier", 4, 6),
        node(42, "CFG", "return_statement", 1, 8),
        node(17, "AST", "function_definition"),
        node(61, "DFG", "USE", 4, 6),
        node(5, "AST", "return_statement", 1, 8),
        node(18, "CFG", "FUNCTION_EXIT", None),
        node(75, "DFG", "DEF", 0, 1),
    ], [
        (5, 30, "AST"), (17, 5, "AST"), (5, 42, "AST_CFG"), (30, 61, "AST_DFG"),
        (75, 61, "DEF_USE"), (42, 18, "CFG_TRUE"), (42, 18, "CFG_FALSE"),
        (42, 42, "CFG_LOOP_BACK"),
    ])


def test_exact_rows_sparse_ids_and_flow_degrees(sample):
    vocab = fit(sample)
    rows = structural_features(sample, vocab)
    expected = [(2, 1, 1, 2), (1, 2, 3, 7), (0, 0, 1, 12), (2, 2, 0, 2),
                (1, 1, 2, 7), (0, 2, 0, 0), (0, 0, 1, 1)]
    assert rows == tuple(NodeFeatures(vocab.lookup(n), *values)
                         for n, values in zip(sample.nodes, expected, strict=True))
    assert rows[1].node_type_id != rows[4].node_type_id


def test_label_identity_and_absolute_locations_do_not_leak(sample):
    vocab = fit(sample)
    shifted = sample.model_dump()
    shifted["label"] = 1
    for n in shifted["nodes"]:
        n["id"] += 100
        if n["span"]:
            for key in n["span"]:
                n["span"][key] += 20
    for edge in shifted["edges"]:
        edge["source"] += 100
        edge["target"] += 100
    other = GraphRecord(function_id=999, split="test", line=20, language="cpp", graph=shifted)
    assert structural_features(other.graph, vocab) == structural_features(sample, vocab)


def test_unseen_isolated_and_zero_width_nodes(sample):
    vocab = fit(sample)
    before = vocab.model_dump_json()
    isolated = graph([node(50, "AST", "new_syntax", 9, 9), node(1, "CFG", "IF_MERGE", None)], [])
    assert structural_features(isolated, vocab) == (NodeFeatures(0, 0, 0, 0, 0),) * 2
    assert vocab.model_dump_json() == before


def test_deepest_anchor_independent_of_edge_order(sample):
    vocab = fit(sample)
    extra = [(e.source, e.target, e.type) for e in sample.edges] + [(17, 61, "AST_DFG")]
    forward = structural_features(graph(sample.nodes, extra), vocab)
    assert forward == structural_features(graph(sample.nodes, reversed(extra)), vocab)
    assert forward[3].ast_depth == 2 and forward[3].in_degree == 3


def test_deep_forest_without_recursion():
    nodes = [node(i, "AST", "block") for i in range(1501)]
    g = graph(nodes, [(i, i + 1, "AST") for i in range(1499)])
    rows = structural_features(g, fit(g))
    assert rows[-2].ast_depth == 1499
    assert rows[-1].ast_depth == 0


@pytest.mark.parametrize("edge,reason", [((30, 17, "AST"), "cycle"), ((17, 30, "AST"), "multiple parents")])
def test_invalid_ast_rejected(sample, edge, reason):
    edges = [(e.source, e.target, e.type) for e in sample.edges]
    with pytest.raises(ValueError, match=reason):
        structural_features(graph(sample.nodes, edges + [edge]), fit(sample))
