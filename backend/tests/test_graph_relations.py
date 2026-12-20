"""Synthetic edge encoding checks with sparse IDs and mixed graph families."""

import pytest

from backend.ml.graphs import (
    RELATION_IDS,
    REVERSE_RELATION_IDS,
    EdgeType,
    EncodedEdge,
    FunctionGraph,
    encode_edges,
)


def graph(edges, label=0):
    span = dict(start_byte=0, end_byte=1, start_line=1, end_line=1)
    nodes = [
        dict(id=i, graph_type=family, type=kind, span=span)
        for i, family, kind in [
            (30, "AST", "function_definition"), (8, "CFG", "IF_CONDITION"),
            (11, "DFG", "USE"), (4, "AST", "identifier"),
            (60, "DFG", "DEF"), (6, "CFG", "return_statement"),
        ]
    ]
    return FunctionGraph(label=label, nodes=nodes, edges=[
        dict(source=a, target=b, type=t) for a, b, t in edges
    ])


def test_complete_fixed_mapping():
    assert set(RELATION_IDS) == set(REVERSE_RELATION_IDS) == set(EdgeType)
    assert set(RELATION_IDS.values()) == set(range(17))
    assert set(REVERSE_RELATION_IDS.values()) == set(range(17, 34))
    with pytest.raises(TypeError):
        RELATION_IDS[EdgeType.AST] = 100


def test_sparse_endpoints_reverse_anchors_and_data_flow():
    g = graph([(30, 4, "AST"), (30, 8, "AST_CFG"), (4, 11, "AST_DFG"), (60, 11, "DEF_USE")])
    original = g.model_dump_json()
    forward = (EncodedEdge(0, 3, 0), EncodedEdge(0, 1, 15), EncodedEdge(3, 2, 16), EncodedEdge(4, 2, 14))
    assert encode_edges(g) == forward
    assert encode_edges(g, add_reverse=True) == forward + (
        EncodedEdge(3, 0, 17), EncodedEdge(1, 0, 32), EncodedEdge(2, 3, 33), EncodedEdge(2, 4, 31),
    )
    assert g.model_dump_json() == original


@pytest.mark.parametrize("relation", [kind for kind in EdgeType if kind.startswith("CFG")])
def test_each_control_relation_has_its_own_inverse(relation):
    g = graph([(8, 6, relation)])
    assert encode_edges(g, add_reverse=True) == (
        (1, 5, RELATION_IDS[relation]), (5, 1, REVERSE_RELATION_IDS[relation]),
    )


def test_parallel_opposite_duplicate_and_self_loop_edges():
    edges = [(8, 6, "CFG_TRUE"), (8, 6, "CFG_FALSE"), (6, 8, "CFG_TRUE"),
             (8, 6, "CFG_TRUE"), (6, 6, "CFG_LOOP_BACK")]
    encoded = encode_edges(graph(edges), add_reverse=True)
    assert encoded == (
        (1, 5, 2), (1, 5, 3), (5, 1, 2), (1, 5, 2), (5, 5, 4),
        (5, 1, 19), (5, 1, 20), (1, 5, 19), (5, 1, 19), (5, 5, 21),
    )
    assert encode_edges(graph(edges, label=1), add_reverse=True) == encoded
    assert encode_edges(graph(reversed(edges))) == tuple(reversed(encoded[:5]))


def test_no_edges():
    assert encode_edges(graph([])) == encode_edges(graph([]), add_reverse=True) == ()
