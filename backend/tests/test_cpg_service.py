"""
Code property graph tests: AST + CFG + DFG merged and cross-linked, for all
five languages, plus a performance guard on the linking step.
"""

import time

import pytest

from app.services.analyzer import analyze_code
from app.services.ast_service import build_ast_graph
from app.services.cpg_service import _containing_spans, build_cpg
from app.services.parser_service import get_parser

PROGRAMS = {
    "c": "int f(int n) {\n  int x = n;\n  if (x > 0) { x = x - 1; }\n  return x;\n}\n",
    "cpp": "int f(int n) {\n  int x = n;\n  if (x > 0) { x = x - 1; }\n  return x;\n}\n",
    "java": "class A { int f(int n) {\n  int x = n;\n  if (x > 0) { x = x - 1; }\n  return x;\n} }\n",
    "javascript": "function f(n) {\n  let x = n;\n  if (x > 0) { x = x - 1; }\n  return x;\n}\n",
    "python": "def f(n):\n    x = n\n    if x > 0:\n        x = x - 1\n    return x\n",
}


def cpg_for(language):
    root = get_parser(language).parse(PROGRAMS[language].encode()).root_node
    return build_cpg(root), root


@pytest.mark.parametrize("language", PROGRAMS)
def test_cpg_contains_all_three_graphs(language):
    cpg, _ = cpg_for(language)
    meta = cpg["metadata"]
    for key in ("ast_nodes", "cfg_nodes", "dfg_nodes", "cfg_edges", "dfg_edges",
                "ast_cfg_edges", "ast_dfg_edges"):
        assert meta[key] > 0, f"{language}: {key} is 0"
    graph_types = {n["graph_type"] for n in cpg["nodes"]}
    assert graph_types == {"AST", "CFG", "DFG"}


@pytest.mark.parametrize("language", PROGRAMS)
def test_node_ids_are_unique_and_edges_resolve(language):
    cpg, _ = cpg_for(language)
    ids = [n["id"] for n in cpg["nodes"]]
    assert len(ids) == len(set(ids))
    id_set = set(ids)
    for edge in cpg["edges"]:
        assert edge["source"] in id_set and edge["target"] in id_set


@pytest.mark.parametrize("language", PROGRAMS)
def test_metadata_totals_match_contents(language):
    cpg, _ = cpg_for(language)
    meta = cpg["metadata"]
    assert meta["total_nodes"] == len(cpg["nodes"])
    assert meta["total_edges"] == len(cpg["edges"])
    assert meta["total_nodes"] == meta["ast_nodes"] + meta["cfg_nodes"] + meta["dfg_nodes"]


@pytest.mark.parametrize("language", PROGRAMS)
def test_every_located_dfg_node_links_to_its_identifier(language):
    cpg, _ = cpg_for(language)
    nodes = {n["id"]: n for n in cpg["nodes"]}
    links = [e for e in cpg["edges"] if e["type"] == "AST_DFG"]
    dfg_ids = [n["id"] for n in cpg["nodes"] if n["graph_type"] == "DFG"]
    assert {e["target"] for e in links} == set(dfg_ids)
    for edge in links:
        ast, dfg = nodes[edge["source"]], nodes[edge["target"]]
        assert ast["type"] == "identifier"
        assert ast["text"] == dfg["variable"]
        assert (ast["start_byte"], ast["end_byte"]) == (dfg["start_byte"], dfg["end_byte"])


@pytest.mark.parametrize("language", PROGRAMS)
def test_each_located_cfg_node_links_to_exactly_one_ast_node(language):
    cpg, _ = cpg_for(language)
    nodes = {n["id"]: n for n in cpg["nodes"]}
    located = [n for n in cpg["nodes"] if n["graph_type"] == "CFG" and n.get("start_byte") is not None]
    links = [e for e in cpg["edges"] if e["type"] == "AST_CFG"]
    targets = [e["target"] for e in links]
    assert sorted(targets) == sorted(n["id"] for n in located)
    for edge in links:
        ast, cfg = nodes[edge["source"]], nodes[edge["target"]]
        assert ast["start_byte"] <= cfg["start_byte"] and ast["end_byte"] >= cfg["end_byte"]


def test_indexed_containment_matches_preorder_scan():
    # Includes crossing equal-length spans, adjacent siblings, empty spans,
    # shared endpoints, and queries beyond the source boundaries.
    spans = [(0, 30), (2, 15), (4, 12), (3, 11), (5, 8), (8, 10), (15, 30), (20, 20)]
    index = {span: i for i, span in enumerate(spans)}
    missing = {(a, b) for a in range(32) for b in range(a, 32)} - index.keys()
    expected = {}
    for left, right in missing:
        containing = [(a, b) for a, b in spans if a <= left and b >= right]
        if containing:
            winner = min(containing, key=lambda span: span[1] - span[0])
            expected[left, right] = index[winner]
    assert _containing_spans(index, missing) == expected


def test_sparse_fallback_boundaries_and_shared_query_ends():
    index = {(None, 99): -1, (0, None): -2, (0, 100): 0, (7, 43): 1,
             (2, 38): 2, (3, 19): 3, (51, 65): 4, (1, 9): 5}
    missing = {(5, 10), (8, 30), (4, 30), (50, 60), (50, 101)}
    assert _containing_spans(index, missing) == {
        (5, 10): 3, (8, 30): 1, (4, 30): 2, (50, 60): 0,
    }


def test_nonexact_span_lookup_scaling():
    # Force a distinct fallback per CFG node, bypassing exact-span hits.
    def timed(count):
        index = {(4 * i, 4 * i + 3): i for i in range(count)}
        expected = {(4 * i + 1, 4 * i + 2): i for i in range(count)}
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            actual = _containing_spans(index, expected.keys())
            durations.append(time.perf_counter() - start)
            assert actual == expected
        return min(durations)

    small, large = timed(2000), timed(16000)
    assert large < 30 * max(small, 0.001)


def test_fallback_edges_keep_cfg_order_offsets_and_preorder_ties(monkeypatch):
    from app.services import cpg_service

    def graph(spans):
        return {
            "nodes": [
                {"id": i, "type": "statement", "start_byte": a, "end_byte": b}
                for i, (a, b) in enumerate(spans)
            ],
            "edges": [],
        }

    ast = graph([(0, 30), (2, 15), (2, 15), (5, 9), (9, 13), (None, None)])
    cfg = graph([(9, 9), (2, 15), (7, 12), (None, None), (7, 12), (31, 32), (1, 20)])
    monkeypatch.setattr(cpg_service, "build_ast_graph", lambda root: ast)
    monkeypatch.setattr(cpg_service, "build_cfg", lambda root: cfg)
    monkeypatch.setattr(cpg_service, "build_dfg", lambda root, **kwargs: graph([]))
    result = build_cpg(None)
    assert [(e["source"], e["target"]) for e in result["edges"] if e["type"] == "AST_CFG"] == [
        (3, 6), (1, 7), (1, 8), (1, 10), (0, 12),
    ]
    assert result["metadata"]["ast_cfg_edges"] == 5


def test_ast_graph_is_a_tree_matching_tree_sitter():
    root = get_parser("c").parse(PROGRAMS["c"].encode()).root_node
    ast = build_ast_graph(root)

    def count(node):
        return 1 + sum(count(c) for c in node.children)

    assert len(ast["nodes"]) == count(root)
    assert len(ast["edges"]) == len(ast["nodes"]) - 1
    parents = [n for n in ast["nodes"] if n["parent_id"] is None]
    assert len(parents) == 1 and parents[0]["type"] == "translation_unit"


def test_analysis_scales_roughly_linearly():
    """
    Linking used to scan every AST node per CFG/DFG node: a 109 KB file took
    ~140 s. With span indexes it is ~1.5 s. The bound here is generous so it
    only fails on a return to super-linear behaviour, not on a slow machine.
    """

    fn = ("int f{i}(int n) {{ int x = n; char buf[16]; "
          "if (x > 0) {{ strcpy(buf, getenv(\"A\")); }} "
          "for (int i = 0; i < n; i++) {{ x += i * n; }} return x; }}\n")

    def timed(count):
        code = "".join(fn.format(i=i) for i in range(count))
        start = time.perf_counter()
        analyze_code(code, "c")
        return time.perf_counter() - start

    timed(20)  # warm-up
    small, large = timed(100), timed(800)
    assert large < 30, f"800 functions took {large:.1f}s"
    # 8x the input; quadratic behaviour shows up as ~64x.
    assert large / max(small, 1e-3) < 25, f"scaling ratio {large / small:.1f}"
