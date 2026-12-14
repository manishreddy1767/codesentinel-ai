"""
Per-construct CFG tests across all five supported languages.

Each construct is written once per language and checked against the same
structural expectations, so a grammar that silently produces an empty or
partial graph fails here. (Before this file existed, Java and JavaScript
produced zero CFG nodes and Python dropped else/elif branches, and nothing
noticed.)
"""

from collections import Counter, deque

import pytest

from app.services.cfg_service import build_cfg
from app.services.parser_service import get_parser

LANGUAGES = ["c", "cpp", "java", "javascript", "python"]


def cfg_for(language, code):
    tree = get_parser(language).parse(code.encode("utf-8"))
    return build_cfg(tree.root_node)


def wrap(language, body_c_like, body_python):
    """Put a function body into a function for the given language."""

    if language == "python":
        indented = "\n".join("    " + line for line in body_python.strip("\n").splitlines())
        return f"def f(n):\n{indented}\n"
    if language == "java":
        return f"class A {{ int f(int n) {{ {body_c_like} }} }}"
    if language == "javascript":
        return f"function f(n) {{ {body_c_like} }}"
    return f"int f(int n) {{ {body_c_like} }}"


def types(graph):
    return Counter(n["type"] for n in graph["nodes"])


def edge_types(graph):
    return Counter(e["type"] for e in graph["edges"])


def node_of(graph, node_type):
    matches = [n for n in graph["nodes"] if n["type"] == node_type]
    assert matches, f"no {node_type} node in {types(graph)}"
    return matches[0]


def successors(graph, node_id):
    return [(e["target"], e["type"]) for e in graph["edges"] if e["source"] == node_id]


def reachable(graph, start):
    seen, queue = {start}, deque([start])
    while queue:
        current = queue.popleft()
        for target, _ in successors(graph, current):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def assert_well_formed(graph):
    """Invariants every CFG must satisfy."""

    ids = {n["id"] for n in graph["nodes"]}
    for edge in graph["edges"]:
        assert edge["source"] in ids and edge["target"] in ids

    entries = [n["id"] for n in graph["nodes"] if n["type"] in {"FUNCTION_ENTRY", "MODULE_ENTRY"}]
    assert entries, "no entry node"
    covered = set().union(*(reachable(graph, e) for e in entries))
    orphans = ids - covered
    assert not orphans, f"nodes unreachable from any entry: {orphans}"


# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_attributed_forward_and_backward_jumps(language):
    graph = cfg_for(language, """void f(void) {
        [[unlikely]] goto later;
        dead();
        earlier: return;
        [[likely]] later: goto earlier;
    }""")
    assert_well_formed(graph)
    assert types(graph)["expression_statement"] == 0
    ids = {node["text"]: node["id"] for node in graph["nodes"]}
    for name in ("earlier", "later"):
        assert successors(graph, ids[f"goto {name};"]) == [(ids[name], "CFG_GOTO")]


@pytest.mark.parametrize("language, source", [
    ("go", "package main\nfunc f(){goto later; dead(); earlier: return; later: goto earlier}"),
    ("csharp", "class A {void F(){goto later; Dead(); earlier: return; later: goto earlier;}}"),
    ("php", "<?php function f(){goto later; dead(); earlier: return; later: goto earlier;}"),
    ("php", "<?php goto later; dead(); earlier: return; later: goto earlier;"),
])
def test_goto_direct_label_targets(language, source):
    graph = cfg_for(language, source)
    assert types(graph)["expression_statement"] == 0
    jumps = [n["id"] for n in graph["nodes"] if n["type"] == "GOTO"]
    labels = {n["text"]: n["id"] for n in graph["nodes"] if n["type"] == "LABEL"}
    assert len(jumps) == 2
    assert successors(graph, jumps[0]) == [(labels["later"], "CFG_GOTO")]
    assert successors(graph, labels["later"]) == [(jumps[1], "CFG")]
    assert successors(graph, jumps[1]) == [(labels["earlier"], "CFG_GOTO")]
    assert successors(graph, labels["earlier"]) == [(node_of(graph, "return_statement")["id"], "CFG")]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_forward_skips_dead_code_and_enters_nested_label(language):
    graph = cfg_for(language, """int f(int n) {
        goto done;
        n++;
        if (n) { n--; done: return n; }
        return 0;
    }""")
    assert_well_formed(graph)
    assert [n["id"] for n in graph["nodes"]] == list(range(len(graph["nodes"])))
    assert types(graph)["IF_CONDITION"] == types(graph)["expression_statement"] == 0
    assert types(graph)["return_statement"] == 1
    marker = node_of(graph, "LABEL")
    assert marker["text"] == "done"
    assert successors(graph, node_of(graph, "GOTO")["id"]) == [(marker["id"], "CFG_GOTO")]
    assert successors(graph, marker["id"]) == [(node_of(graph, "return_statement")["id"], "CFG")]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_backward_and_stacked_labels_preserve_fallthrough(language):
    graph = cfg_for(language, "int f(int n){ n++; first: again: n--; if(n) goto again; return n; }")
    assert_well_formed(graph)
    ids = {node["text"]: node["id"] for node in graph["nodes"]}
    assert successors(graph, ids["n++;"]) == [(ids["first"], "CFG")]
    assert successors(graph, ids["first"]) == [(ids["again"], "CFG")]
    assert successors(graph, ids["again"]) == [(ids["n--;"], "CFG")]
    assert successors(graph, ids["goto again;"]) == [(ids["again"], "CFG_GOTO")]
    assert (ids["goto again;"], "CFG_TRUE") in successors(graph, node_of(graph, "IF_CONDITION")["id"])


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_backward_reaches_initially_disconnected_label(language):
    graph = cfg_for(language, "int f(){goto later; earlier: return 1; later: goto earlier;}")
    assert_well_formed(graph)
    ids = {node["text"]: node["id"] for node in graph["nodes"]}
    for name in ("earlier", "later"):
        assert successors(graph, ids[f"goto {name};"]) == [(ids[name], "CFG_GOTO")]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_out_of_switch_and_loop_has_no_fallthrough(language):
    graph = cfg_for(language, """int f(int n) {
        while (n) {
            switch (n) { case 1: goto done; default: break; }
            n--;
        }
        done: return n;
    }""")
    assert_well_formed(graph)
    jump = node_of(graph, "GOTO")["id"]
    label = node_of(graph, "LABEL")["id"]
    assert successors(graph, jump) == [(label, "CFG_GOTO")]
    assert successors(graph, node_of(graph, "WHILE_EXIT")["id"]) == [(label, "CFG")]
    assert edge_types(graph)["CFG_FALLTHROUGH"] == 0


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_goto_labels_are_function_local_and_unresolved_jumps_stop(language):
    graph = cfg_for(language, """int f(){goto end; skip(); end: return 1;}
        int g(){goto end; end: return 2;}
        int h(){goto end; return 3;}""")
    jumps = [n["id"] for n in graph["nodes"] if n["type"] == "GOTO"]
    labels = [n["id"] for n in graph["nodes"] if n["type"] == "LABEL"]
    assert len(jumps) == 3 and len(labels) == 2
    assert successors(graph, jumps[0]) == [(labels[0], "CFG_GOTO")]
    assert successors(graph, jumps[1]) == [(labels[1], "CFG_GOTO")]
    assert successors(graph, jumps[2]) == []
    assert types(graph)["return_statement"] == 2


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_case_inside_if_can_bypass_condition(language):
    graph = cfg_for(language, """void f(int n) {
        switch (n) {
            case 1: if (n) { case 2: break; }
            default: n++;
        }
    }""")
    first, second = [n["id"] for n in graph["nodes"] if n["type"] == "CASE"]
    dispatch = node_of(graph, "SWITCH_CONDITION")["id"]
    assert (second, "CFG_CASE") in successors(graph, dispatch)
    branch = node_of(graph, "IF_CONDITION")["id"]
    assert successors(graph, first) == [(branch, "CFG")]
    assert (second, "CFG_TRUE") in successors(graph, branch)
    assert successors(graph, second) == [(node_of(graph, "BREAK")["id"], "CFG")]
    assert successors(graph, node_of(graph, "BREAK")["id"]) == [
        (node_of(graph, "SWITCH_EXIT")["id"], "CFG_BREAK")
    ]
    assert successors(graph, node_of(graph, "IF_MERGE")["id"]) == [
        (node_of(graph, "DEFAULT")["id"], "CFG_FALLTHROUGH")
    ]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_default_in_loop_around_nested_switch(language):
    graph = cfg_for(language, """void f(int n) {
        switch (n) {
            case 1: while (n) {
                default: switch (n - 1) { case 3: break; }
                break;
            }
            case 2: break;
        }
    }""")
    outer, inner = [n["id"] for n in graph["nodes"] if n["type"] == "SWITCH_CONDITION"]
    default = node_of(graph, "DEFAULT")["id"]
    assert (default, "CFG_DEFAULT") in successors(graph, outer)
    assert "CFG_FALSE" not in dict(successors(graph, outer)).values()
    assert successors(graph, default) == [(inner, "CFG")]
    inner_exit, outer_exit = [n["id"] for n in graph["nodes"] if n["type"] == "SWITCH_EXIT"]
    assert (inner_exit, "CFG_FALSE") in successors(graph, inner)
    loop_exit = node_of(graph, "WHILE_EXIT")["id"]
    assert [successors(graph, n["id"]) for n in graph["nodes"] if n["type"] == "BREAK"] == [
        [(inner_exit, "CFG_BREAK")], [(loop_exit, "CFG_BREAK")], [(outer_exit, "CFG_BREAK")]
    ]
    assert successors(graph, loop_exit)[0][1] == "CFG_FALLTHROUGH"


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_dispatch_stacked_labels_and_default_fallthrough(language):
    graph = cfg_for(language, """int f(int n) {
        switch (n) {
            ignored();
            case 1: case 2: n++;
            default: { n--; }
            case 3: break; unreachable();
        }
        return n;
    }""")
    assert_well_formed(graph)
    ids = {node["text"]: node["id"] for node in graph["nodes"]}
    condition = node_of(graph, "SWITCH_CONDITION")["id"]
    exit_id = node_of(graph, "SWITCH_EXIT")["id"]
    assert set(successors(graph, condition)) == {
        (ids["1"], "CFG_CASE"), (ids["2"], "CFG_CASE"), (ids["3"], "CFG_CASE"),
        (ids["default"], "CFG_DEFAULT"),
    }
    assert successors(graph, ids["1"]) == [(ids["2"], "CFG_FALLTHROUGH")]
    assert successors(graph, ids["n++;"]) == [(ids["default"], "CFG_FALLTHROUGH")]
    assert successors(graph, ids["n--;"]) == [(ids["3"], "CFG_FALLTHROUGH")]
    assert successors(graph, ids["break;"]) == [(exit_id, "CFG_BREAK")]
    assert successors(graph, exit_id) == [(ids["return n;"], "CFG")]
    assert "ignored();" not in ids and "unreachable();" not in ids


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("body", ["", "case 1: return 1;", "case 2: n++;"])
def test_switch_no_default_has_unmatched_path(language, body):
    graph = cfg_for(language, f"int f(int n) {{ switch(n) {{ {body} }} return 0; }}")
    assert_well_formed(graph)
    condition = node_of(graph, "SWITCH_CONDITION")["id"]
    exit_id = node_of(graph, "SWITCH_EXIT")["id"]
    assert (exit_id, "CFG_FALSE") in successors(graph, condition)
    if "n++" in body:
        assert successors(graph, node_of(graph, "expression_statement")["id"]) == [(exit_id, "CFG")]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_all_returns_has_no_fallthrough(language):
    graph = cfg_for(language, "int f(int n){switch(n){case 1: return 1; default: return 2;} return 3;}")
    assert_well_formed(graph)
    assert types(graph)["SWITCH_EXIT"] == 0
    assert edge_types(graph)["CFG_RETURN"] == 2
    assert edge_types(graph)["CFG_FALLTHROUGH"] == 0
    assert not any(node["text"] == "return 3;" for node in graph["nodes"])


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_switch_nested_break_and_continue_targets(language):
    graph = cfg_for(language, """int f(int n) {
        while (n) {
            switch (n) {
                case 1: if (n > 0) break; continue;
                case 2: while (n > 1) { break; } break;
                default: switch (n - 1) { default: break; } break;
            }
            break;
        }
        return n;
    }""")
    assert_well_formed(graph)
    def targets(kind):
        return [successors(graph, n["id"]) for n in graph["nodes"] if n["type"] == kind]

    inner_loop, outer_loop = [n["id"] for n in graph["nodes"] if n["type"] == "WHILE_EXIT"]
    inner_switch, outer_switch = [n["id"] for n in graph["nodes"] if n["type"] == "SWITCH_EXIT"]
    assert targets("BREAK") == [
        [(target, "CFG_BREAK")]
        for target in (outer_switch, inner_loop, outer_switch, inner_switch, outer_switch, outer_loop)
    ]
    assert targets("CONTINUE") == [[(node_of(graph, "WHILE_CONDITION")["id"], "CFG_CONTINUE")]]
    assert edge_types(graph)["CFG_FALLTHROUGH"] == 0


IF_ELSE = (
    "int x = 0; if (n > 0) { x = 1; } else { x = 2; } return x;",
    "x = 0\nif n > 0:\n    x = 1\nelse:\n    x = 2\nreturn x",
)


@pytest.mark.parametrize("language", LANGUAGES)
def test_function_has_entry_and_exit(language):
    graph = cfg_for(language, wrap(language, "return n;", "return n"))
    assert_well_formed(graph)
    entry = node_of(graph, "FUNCTION_ENTRY")
    exit_node = node_of(graph, "FUNCTION_EXIT")
    assert exit_node["id"] in reachable(graph, entry["id"])


@pytest.mark.parametrize("language", LANGUAGES)
def test_if_else_has_both_branches_and_merges(language):
    graph = cfg_for(language, wrap(language, *IF_ELSE))
    assert_well_formed(graph)

    condition = node_of(graph, "IF_CONDITION")
    labels = sorted(t for _, t in successors(graph, condition["id"]))
    assert labels == ["CFG_FALSE", "CFG_TRUE"]

    # Both branch statements are real statement nodes, not an opaque block.
    texts = [n["text"] for n in graph["nodes"]]
    assert any("x = 1" in t for t in texts)
    assert any("x = 2" in t for t in texts)
    assert "block" not in types(graph)

    merge = node_of(graph, "IF_MERGE")
    assert len([e for e in graph["edges"] if e["target"] == merge["id"]]) == 2


@pytest.mark.parametrize("language", LANGUAGES)
def test_if_without_else_falls_through_on_false(language):
    graph = cfg_for(language, wrap(language, "if (n) { n = 1; } return n;", "if n:\n    n = 1\nreturn n"))
    condition = node_of(graph, "IF_CONDITION")
    merge = node_of(graph, "IF_MERGE")
    assert (merge["id"], "CFG_FALSE") in successors(graph, condition["id"])


@pytest.mark.parametrize("language", ["c", "cpp", "java", "javascript", "python"])
def test_else_if_chain(language):
    if language == "python":
        code = wrap(language, "", "if n == 1:\n    n = 10\nelif n == 2:\n    n = 20\nelse:\n    n = 30\nreturn n")
    else:
        code = wrap(language, "if (n == 1) { n = 10; } else if (n == 2) { n = 20; } else { n = 30; } return n;", "")
    graph = cfg_for(language, code)
    assert_well_formed(graph)

    assert types(graph)["IF_CONDITION"] == 2
    texts = " ".join(n["text"] for n in graph["nodes"])
    for value in ("10", "20", "30"):
        assert f"n = {value}" in texts
    # Second condition is reached by the first one's false edge.
    first, second = [n for n in graph["nodes"] if n["type"] == "IF_CONDITION"]
    assert (second["id"], "CFG_FALSE") in successors(graph, first["id"])


@pytest.mark.parametrize("language", LANGUAGES)
def test_while_loop_has_back_edge_and_exit(language):
    graph = cfg_for(language, wrap(language, "while (n > 0) { n = n - 1; } return n;",
                                   "while n > 0:\n    n = n - 1\nreturn n"))
    assert_well_formed(graph)

    condition = node_of(graph, "WHILE_CONDITION")
    loop_exit = node_of(graph, "WHILE_EXIT")
    assert (loop_exit["id"], "CFG_FALSE") in successors(graph, condition["id"])
    back = [e for e in graph["edges"] if e["type"] == "CFG_LOOP_BACK"]
    assert back and all(e["target"] == condition["id"] for e in back)


@pytest.mark.parametrize("language", LANGUAGES)
def test_break_goes_to_loop_exit(language):
    graph = cfg_for(language, wrap(language, "while (n) { if (n == 3) break; n--; } return n;",
                                   "while n:\n    if n == 3:\n        break\n    n -= 1\nreturn n"))
    assert_well_formed(graph)

    brk = node_of(graph, "BREAK")
    loop_exit = node_of(graph, "WHILE_EXIT")
    assert successors(graph, brk["id"]) == [(loop_exit["id"], "CFG_BREAK")]


@pytest.mark.parametrize("language", ["c", "cpp", "java", "javascript"])
def test_c_style_for_loop(language):
    init = "let i = 0" if language == "javascript" else "int i = 0"
    graph = cfg_for(language, wrap(language, f"for ({init}; i < n; i++) {{ if (i == 2) continue; n += i; }} return n;", ""))
    assert_well_formed(graph)

    for node_type in ("FOR_INITIALIZER", "FOR_CONDITION", "FOR_UPDATE", "FOR_EXIT"):
        node_of(graph, node_type)

    update = node_of(graph, "FOR_UPDATE")
    condition = node_of(graph, "FOR_CONDITION")
    assert (condition["id"], "CFG_LOOP_BACK") in successors(graph, update["id"])

    # continue goes to the update clause, not straight to the condition.
    cont = node_of(graph, "CONTINUE")
    assert successors(graph, cont["id"]) == [(update["id"], "CFG_CONTINUE")]


@pytest.mark.parametrize("language", ["c", "cpp", "java", "javascript"])
def test_infinite_for_without_break_has_no_fallthrough(language):
    graph = cfg_for(language, wrap(language, "for (;;) { n++; }", ""))
    assert "FOR_EXIT" not in types(graph)
    exit_node = node_of(graph, "FUNCTION_EXIT")
    assert not [e for e in graph["edges"] if e["target"] == exit_node["id"]]


@pytest.mark.parametrize(
    "language, code",
    [
        ("python", "def f(xs):\n    for x in xs:\n        g(x)\n    return 1\n"),
        ("java", "class A { int f(int[] xs) { for (int x : xs) { g(x); } return 1; } }"),
        ("javascript", "function f(xs) { for (const x of xs) { g(x); } return 1; }"),
    ],
)
def test_range_for_loop(language, code):
    graph = cfg_for(language, code)
    assert_well_formed(graph)
    condition = node_of(graph, "FOR_CONDITION")
    assert condition["text"] == "xs"
    labels = {t for _, t in successors(graph, condition["id"])}
    assert labels == {"CFG_TRUE", "CFG_FALSE"}
    assert edge_types(graph)["CFG_LOOP_BACK"] == 1


@pytest.mark.parametrize("language", ["c", "cpp", "java", "javascript"])
def test_do_while_runs_body_first(language):
    graph = cfg_for(language, wrap(language, "do { n--; } while (n > 0); return n;", ""))
    assert_well_formed(graph)

    entry = node_of(graph, "FUNCTION_ENTRY")
    (first, _), = successors(graph, entry["id"])
    assert "n--" in graph["nodes"][first]["text"]

    condition = node_of(graph, "DO_CONDITION")
    assert (first, "CFG_LOOP_BACK") in successors(graph, condition["id"])
    node_of(graph, "DO_EXIT")


@pytest.mark.parametrize("language", LANGUAGES)
def test_return_edges_to_exit_and_drops_unreachable_code(language):
    graph = cfg_for(language, wrap(language, "return 1; n = 99;", "return 1\nn = 99"))
    ret = node_of(graph, "return_statement")
    exit_node = node_of(graph, "FUNCTION_EXIT")
    assert successors(graph, ret["id"]) == [(exit_node["id"], "CFG_RETURN")]
    assert not any("99" in n["text"] for n in graph["nodes"] if n["type"] != "FUNCTION_ENTRY")


@pytest.mark.parametrize(
    "language, code",
    [
        ("python", "def f():\n    try:\n        g()\n    except E:\n        h()\n    finally:\n        k()\n"),
        ("java", "class A { void f() { try { g(); } catch (E e) { h(); } finally { k(); } } }"),
        ("javascript", "function f() { try { g(); } catch (e) { h(); } finally { k(); } }"),
    ],
)
def test_try_catch_finally(language, code):
    graph = cfg_for(language, code)
    assert_well_formed(graph)

    try_node = node_of(graph, "TRY")
    labels = Counter(t for _, t in successors(graph, try_node["id"]))
    assert labels["CFG_EXCEPTION"] == 1  # one handler

    merge = node_of(graph, "TRY_MERGE")
    # Both the normal path and the handler reach the merge before finally.
    assert len([e for e in graph["edges"] if e["target"] == merge["id"]]) == 2
    finally_stmt = next(n for n in graph["nodes"] if "k()" in n["text"] and n["type"] != "FUNCTION_ENTRY")
    assert finally_stmt["id"] in reachable(graph, merge["id"])


@pytest.mark.parametrize(
    "language, code",
    [
        ("python", "def f(x):\n    if x:\n        raise ValueError()\n    return x\n"),
        ("java", "class A { int f(int x) { if (x > 0) { throw new RuntimeException(); } return x; } }"),
        ("javascript", "function f(x) { if (x) { throw new Error(); } return x; }"),
    ],
)
def test_throw_edges_to_exit(language, code):
    graph = cfg_for(language, code)
    assert edge_types(graph)["CFG_THROW"] == 1


def test_python_module_level_script_gets_a_cfg():
    graph = cfg_for("python", "import os\nuser = input()\nif user:\n    os.system(user)\n")
    assert_well_formed(graph)
    node_of(graph, "MODULE_ENTRY")
    assert any("os.system(user)" in n["text"] for n in graph["nodes"])


def test_javascript_top_level_and_arrow_functions():
    graph = cfg_for("javascript", "const g = (a) => a * 2;\nconst h = (a) => { return a; };\nconsole.log(g(1));\n")
    assert_well_formed(graph)
    assert types(graph)["FUNCTION_ENTRY"] == 2
    node_of(graph, "MODULE_ENTRY")


def test_multiple_functions_each_get_their_own_graph():
    graph = cfg_for("c", "int a() { return 1; }\nint b() { return 2; }\n")
    assert types(graph)["FUNCTION_ENTRY"] == 2
    assert types(graph)["FUNCTION_EXIT"] == 2


def test_c_prototype_without_body_is_skipped():
    graph = cfg_for("c", "int a(int x);\n")
    assert graph == {"nodes": [], "edges": []}


@pytest.mark.parametrize("language", LANGUAGES)
def test_malformed_source_does_not_raise(language):
    graph = cfg_for(language, wrap(language, "if (n > { while ) return", "if n >\n  while\n"))
    assert isinstance(graph["nodes"], list)


@pytest.mark.parametrize("language", LANGUAGES)
def test_nodes_carry_source_positions(language):
    graph = cfg_for(language, wrap(language, *IF_ELSE))
    for node in graph["nodes"]:
        if node["start_byte"] is not None:
            assert node["start_line"] >= 1
            assert node["end_byte"] >= node["start_byte"]
