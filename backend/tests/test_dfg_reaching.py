"""C and C++ reaching definitions, identified by source line."""

import pytest

from app.services.cfg_service import build_cfg
from app.services.dfg_service import build_dfg
from app.services.parser_service import get_parser

pytestmark = pytest.mark.parametrize("language", ["c", "cpp"])


def reaching(language, code, name="x"):
    root = get_parser(language).parse(code.encode()).root_node
    assert not root.has_error
    graph = build_dfg(root)
    assert graph == build_dfg(root, cfg=build_cfg(root))
    nodes = graph["nodes"]
    assert [n["id"] for n in nodes] == list(range(len(nodes)))
    result = []
    for edge in graph["edges"]:
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        assert edge["type"] == "DEF_USE"
        assert (source["type"], target["type"]) == ("DEF", "USE")
        assert source["variable"] == target["variable"]
        if source["variable"] == name:
            result.append((source["start_line"], target["start_line"]))
    return sorted(result)


def test_branch_join_kills_prebranch_definition(language):
    code = """int f(int c, int x) {
        if (c) x = 1;
        else x = 2;
        return x;
    }"""
    assert reaching(language, code) == [(2, 4), (3, 4)]


def test_conditional_assignments_join_before_next_read(language):
    code = """int f(int c, int x) {
        c ? (x = 1)
          : (x = x + 2);
        x += 3;
        return x;
    }"""
    assert reaching(language, code) == [(1, 3), (2, 4), (3, 4), (4, 5)]


def test_short_circuit_loop_and_reassignment(language):
    code = """int f(int n, int x) {
        while (n--) {
            n && (x = x + 1);
            n || (x = 2);
        }
        return x;
    }"""
    assert reaching(language, code) == [(1, 3), (1, 6), (3, 3), (3, 6), (4, 3), (4, 6)]


def test_short_circuit_predicate_only_skips_write_on_false_path(language):
    code = """int f(int c, int x) {
        if (c && (x = next()))
            return x;
        return x;
    }"""
    assert reaching(language, code) == [(1, 4), (2, 3), (2, 4)]


def test_shadowing_starts_before_initializer_each_iteration(language):
    code = """int f(int n, int x) {
        while (n--) {
            int x = x;
            x++;
        }
        return x;
    }"""
    assert reaching(language, code) == [(1, 6), (3, 4)]


def test_partial_branch_and_early_return(language):
    code = """int f(int c, int x) {
        if (c) x = 1;
        if (c < 0) { x = 2; return x; }
        return x;
    }"""
    assert reaching(language, code) == [(1, 4), (2, 4), (3, 3)]


def test_zero_iterations_and_loop_carried_reassignment(language):
    code = """int f(int n, int x) {
        while (n--) {
            x = x + 1;
        }
        return x;
    }"""
    assert reaching(language, code) == [(1, 3), (1, 5), (3, 3), (3, 5)]


def test_for_update_runs_after_body_and_continue(language):
    code = """int f(int n) {
        for (int x = 0;
             x < n;
             ++x) {
            if (n > 2) continue;
            x = 3;
        }
        return n;
    }"""
    assert reaching(language, code) == [(2, 3), (2, 4), (4, 3), (4, 4), (6, 4)]


def test_do_while_break_and_kill(language):
    code = """int f(int n, int x) {
        do {
            x = 2;
            if (n) break;
            x = 3;
        } while (n--);
        return x;
    }"""
    assert reaching(language, code) == [(3, 7), (5, 7)]


def test_reassignment_after_join_and_read_before_write(language):
    code = """int f(int c, int x) {
        if (c) x = 1;
        x += 2;
        x = x + 1;
        return x;
    }"""
    assert reaching(language, code) == [(1, 3), (2, 3), (3, 4), (4, 5)]


def test_shadowing_and_function_isolation(language):
    code = """int x = 0;
    int f(int c) {
        if (c) { int x = 2; x++; }
        x = 4;
        return x;
    }
    int g() { return x; }"""
    assert reaching(language, code) == [(1, 7), (3, 3), (4, 5)]


def test_switch_fallthrough_and_goto_skip_dead_definitions(language):
    code = """int f(int n, int x) {
        switch (n) {
            case 1: x = 1;
            case 2: x++; break;
            default: goto done;
        }
        x = 4;
        goto done;
        x = 5;
        done: return x;
    }"""
    assert reaching(language, code) == [(1, 4), (1, 10), (3, 4), (7, 10)]


def test_range_or_index_loop_accumulator(language):
    loop = "for (auto v : xs)" if language == "cpp" else "for (int v = 0; v < 3; ++v)"
    code = f"""int f() {{
        int xs[3];
        int x = 0;
        {loop} {{
            x += v;
        }}
        return x;
    }}"""
    assert reaching(language, code) == [(3, 5), (3, 7), (5, 5), (5, 7)]
    if language == "cpp":
        assert reaching(language, code, "v") == [(4, 5)]
        assert reaching(language, code, "xs") == [(2, 4)]
