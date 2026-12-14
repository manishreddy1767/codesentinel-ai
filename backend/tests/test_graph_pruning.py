"""Synthetic, deterministic limits and structural integrity checks."""

import json

import pytest

from backend.ml.graphs import EdgeType, FunctionGraph, GraphLimits, NodeType, prune_cpg
from backend.ml.graphs.extraction import ExtractedFunction, extract_function, extract_jsonl


def function(n):
    return "int f(int x) { if (x) x++; else x--; " + "x += 2; " * n + "return x; }"


@pytest.fixture
def graph():
    result = extract_function(function(8), "c", 1, coarsen=True)
    assert isinstance(result, ExtractedFunction)
    return result.graph


def test_exact_limits_preserve_input(graph):
    result, report = prune_cpg(graph, GraphLimits(max_nodes=len(graph.nodes), max_edges=len(graph.edges)))
    assert result is graph
    assert not report.truncated
    assert report.dropped_nodes == report.dropped_edges == 0


@pytest.mark.parametrize("nodes,edges", [(1, 0), (3, 1), (16, 40), (512, 8), (512, 0), (32, 32)])
def test_limits_remapping_and_determinism(graph, nodes, edges):
    limits = GraphLimits(max_nodes=nodes, max_edges=edges)
    original = graph.model_dump_json()
    result, report = prune_cpg(graph, limits)
    assert report.truncated
    assert report.original_nodes == len(graph.nodes)
    assert report.original_edges == len(graph.edges)
    assert 1 <= report.kept_nodes == len(result.nodes) <= nodes
    assert report.kept_edges == len(result.edges) <= edges
    assert report.dropped_nodes == len(graph.nodes) - len(result.nodes)
    assert report.dropped_edges == len(graph.edges) - len(result.edges)
    assert result.label == graph.label
    assert [n.id for n in result.nodes] == list(range(len(result.nodes)))
    assert any(n.type == "FUNCTION_ENTRY" for n in result.nodes)
    assert all(e.source < len(result.nodes) and e.target < len(result.nodes) for e in result.edges)
    assert FunctionGraph.model_validate_json(result.model_dump_json()) == result
    assert graph.model_dump_json() == original
    reordered = FunctionGraph(label=1, nodes=graph.nodes[::-1], edges=graph.edges[::-1])
    assert prune_cpg(reordered, limits) == (result, report)
    assert prune_cpg(result, limits)[0] == result


def test_preserves_cfg_path_data_flow_and_cross_links(graph):
    result, _ = prune_cpg(graph, GraphLimits(max_nodes=38, max_edges=45))
    assert len(result.nodes) < len(graph.nodes)
    assert {EdgeType.AST, EdgeType.AST_CFG, EdgeType.AST_DFG, EdgeType.DEF_USE, EdgeType.CFG_TRUE,
            EdgeType.CFG_FALSE, EdgeType.CFG_RETURN} <= {e.type for e in result.edges}
    entry = next(n.id for n in result.nodes if n.type == "FUNCTION_ENTRY")
    exit_id = next(n.id for n in result.nodes if n.type == "FUNCTION_EXIT")
    seen, pending = {entry}, [entry]
    while pending:
        current = pending.pop()
        for e in result.edges:
            if e.source == current and e.type.startswith("CFG") and e.target not in seen:
                seen.add(e.target)
                pending.append(e.target)
    assert exit_id in seen

    def relationships(g):
        keys = {n.id: (n.graph_type, n.type, n.span) for n in g.nodes}
        return {(keys[e.source], e.type, keys[e.target]) for e in g.edges}

    assert relationships(result) <= relationships(graph)


def test_oversized_path_keeps_entry_prefix_without_shortcuts():
    # Descending IDs ensure sorting edges alone would retain the tail first.
    nodes = [dict(id=i, type="IF_MERGE", graph_type="CFG") for i in range(10)]
    nodes[0]["type"] = "FUNCTION_EXIT"
    nodes[-1].update(type="FUNCTION_ENTRY", span=dict(start_byte=0, end_byte=8, start_line=1, end_line=1))
    edges = [dict(source=i, target=i - 1, type="CFG") for i in range(9, 0, -1)]
    graph = FunctionGraph(label=0, nodes=nodes, edges=edges)
    result, report = prune_cpg(graph, GraphLimits(max_nodes=5, max_edges=3))
    assert report.truncated
    assert result.nodes[-1].type == "FUNCTION_ENTRY"
    assert result.nodes[0].type == "FUNCTION_EXIT"
    assert {(e.source, e.target) for e in result.edges} == {(4, 3), (3, 2), (1, 0)}


def test_parallel_edges_duplicates_and_self_loops():
    nodes = [dict(id=i, type="IF_MERGE", graph_type=NodeType.CFG) for i in (20, 30)]
    edges = [dict(source=20, target=30, type=t) for t in ("CFG_TRUE", "CFG_TRUE", "CFG_FALSE")]
    edges.append(dict(source=30, target=30, type="CFG_LOOP_BACK"))
    graph = FunctionGraph(label=0, nodes=nodes, edges=edges)
    result, report = prune_cpg(graph, GraphLimits(max_edges=3))
    assert report.kept_edges == 3
    assert {e.type for e in result.edges} == {"CFG_TRUE", "CFG_FALSE", "CFG_LOOP_BACK"}
    assert any(e.source == e.target for e in result.edges)


def test_two_nodes_keep_connected_entry_instead_of_isolated_exit(graph):
    result, report = prune_cpg(graph, GraphLimits(max_nodes=2, max_edges=1))
    assert report.kept_edges == 1
    edge, = result.edges
    assert result.nodes[edge.source].type == "FUNCTION_ENTRY"
    assert result.nodes[edge.target].type == "IF_CONDITION"


def test_nonreturning_function_keeps_reachable_loop():
    span = dict(start_byte=0, end_byte=4, start_line=1, end_line=1)
    graph = FunctionGraph(label=0, nodes=[
        dict(id=0, graph_type="CFG", type="FUNCTION_EXIT"),
        dict(id=5, graph_type="CFG", type="FOR_CONDITION", span=span),
        dict(id=7, graph_type="CFG", type="FUNCTION_ENTRY", span=span),
    ], edges=[dict(source=7, target=5, type="CFG"), dict(source=5, target=5, type="CFG_LOOP_BACK")])
    result, report = prune_cpg(graph, GraphLimits(max_nodes=2, max_edges=2))
    assert [n.type for n in result.nodes] == ["FOR_CONDITION", "FUNCTION_ENTRY"]
    assert {(e.source, e.target) for e in result.edges} == {(1, 0), (0, 0)}
    assert (report.dropped_nodes, report.dropped_edges) == (1, 0)


def test_keep_def_use_before_isolated_syntax_root():
    span = dict(start_byte=0, end_byte=4, start_line=1, end_line=1)
    graph = FunctionGraph(label=1, nodes=[
        dict(id=i, graph_type=family, type=kind, span=span)
        for i, family, kind in [(0, "AST", "translation_unit"), (1, "CFG", "FUNCTION_ENTRY"),
                                (2, "CFG", "FUNCTION_EXIT"), (3, "DFG", "DEF"), (4, "DFG", "USE")]
    ], edges=[dict(source=1, target=2, type="CFG_RETURN"), dict(source=3, target=4, type="DEF_USE")])
    result, _ = prune_cpg(graph, GraphLimits(max_nodes=4, max_edges=2))
    assert {e.type for e in result.edges} == {"CFG_RETURN", "DEF_USE"}


def test_dense_data_flow_keeps_unique_edges_with_bounded_budget():
    span = dict(start_byte=0, end_byte=1, start_line=1, end_line=1)
    nodes = [dict(id=i, graph_type="DFG", type="DEF" if i < 40 else "USE", span=span)
             for i in range(80)]
    edges = [dict(source=i, target=j, type="DEF_USE") for i in range(40) for j in range(40, 80)]
    graph = FunctionGraph(label=1, nodes=nodes, edges=edges + edges[:30] * 3)
    limits = GraphLimits(max_nodes=8, max_edges=11)
    result, report = prune_cpg(graph, limits)
    assert len(result.nodes) == 8
    assert len(set(result.edges)) == 11
    assert report.model_dump()["dropped_edges"] == len(graph.edges) - 11
    reversed_graph = FunctionGraph(label=1, nodes=graph.nodes[::-1], edges=graph.edges[::-1])
    assert prune_cpg(reversed_graph, limits) == (result, report)


@pytest.mark.parametrize("kwargs", [{"max_nodes": 0}, {"max_edges": -1}, {"max_nodes": True}, {"max_edges": 2.5}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        GraphLimits(**kwargs)


def test_offline_default_limits_and_per_function_reporting(tmp_path):
    source = tmp_path / "synthetic.jsonl"
    source.write_text("\n".join(json.dumps({"func": s, "target": 0}) for s in (function(150), "void f(){}", "bad")))
    output = tmp_path / "out"
    counts = extract_jsonl(source, output, language="cpp", coarsen=True, limits=GraphLimits())
    assert counts == {"extracted": 2, "truncated": 1, "failed": 1}
    large, small = map(json.loads, (output / "graphs.jsonl").read_text().splitlines())
    assert large["pruning"]["limits"] == {"max_nodes": 512, "max_edges": 2048}
    assert large["pruning"]["truncated"] and not small["pruning"]["truncated"]
    assert len(large["graph"]["nodes"]) == 512
    assert len(large["graph"]["edges"]) <= 2048


def test_offline_custom_limits_report_removed_counts(tmp_path):
    source = tmp_path / "functions.jsonl"
    source.write_text(json.dumps({"idx": 42, "func": function(8), "target": 1}))
    limits = GraphLimits(max_nodes=7, max_edges=3)
    out = tmp_path / "output"
    counts = extract_jsonl(source, out, split="train", limits=limits)
    assert counts == {"extracted": 1, "truncated": 1, "failed": 0}
    row = json.loads((out / "graphs.jsonl").read_bytes())
    report = row["pruning"]
    assert report["limits"] == limits.model_dump()
    for key, cap in (("nodes", 7), ("edges", 3)):
        assert len(row["graph"][key]) == report[f"kept_{key}"] == cap
        assert report[f"dropped_{key}"] == report[f"original_{key}"] - cap
