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
