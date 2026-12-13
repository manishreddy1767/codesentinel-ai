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
