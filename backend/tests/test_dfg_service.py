"""
Per-construct DFG tests across all five supported languages.

The flows checked here are the ones a vulnerability analysis depends on: a
value read from a source reaching the argument of a sink call. Before this
file existed, call arguments produced no USE nodes at all, Python
assignments were ignored, and parameters were never definitions.
"""

import pytest

from app.services.dfg_service import build_dfg
from app.services.parser_service import get_parser

LANGUAGES = ["c", "cpp", "java", "javascript", "python"]


def dfg_for(language, code):
    tree = get_parser(language).parse(code.encode("utf-8"))
    return build_dfg(tree.root_node)


def defs(graph, variable):
    return [n for n in graph["nodes"] if n["type"] == "DEF" and n["variable"] == variable]


def uses(graph, variable):
    return [n for n in graph["nodes"] if n["type"] == "USE" and n["variable"] == variable]


def def_of_use(graph, use_node):
    """The DEF linked to a USE, or None."""
    sources = [e["source"] for e in graph["edges"] if e["target"] == use_node["id"]]
    assert len(sources) <= 1, "a USE must link to at most one DEF"
    return graph["nodes"][sources[0]] if sources else None


def flows(graph, variable):
    """(def_line, use_line) pairs for a variable."""
    pairs = []
    for use_node in uses(graph, variable):
        definition = def_of_use(graph, use_node)
        if definition is not None:
            pairs.append((definition["start_line"], use_node["start_line"]))
    return pairs


def variables(graph):
    return {n["variable"] for n in graph["nodes"]}


# A source read on line 2 reaching a sink argument on line 3.
SOURCE_TO_SINK = {
    "c": "void f(char *dst) {\n    char *s = getenv(\"X\");\n    strcpy(dst, s);\n}\n",
    "cpp": "void f(char *dst) {\n    char *s = getenv(\"X\");\n    strcpy(dst, s);\n}\n",
    "java": "class A { void f(Statement st) {\n    String s = req.getParameter(\"q\");\n    st.execute(s);\n} }",
    "javascript": "function f(res) {\n    const s = req.query.q;\n    res.send(s);\n}\n",
    "python": "def f(cursor):\n    s = input()\n    cursor.execute(s)\n",
}


@pytest.mark.parametrize("language", LANGUAGES)
def test_value_flows_from_source_to_sink_argument(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])
    assert (2, 3) in flows(graph, "s"), f"{language}: no DEF(s)@2 -> USE(s)@3"


@pytest.mark.parametrize("language", LANGUAGES)
def test_callee_and_member_names_are_not_variables(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])
    for name in ("strcpy", "getenv", "execute", "getParameter", "send", "input", "query", "q"):
        assert name not in variables(graph), f"{language}: {name} recorded as a variable"


@pytest.mark.parametrize("language", LANGUAGES)
def test_object_of_a_method_call_is_a_use(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])
    receiver = {"c": "dst", "cpp": "dst", "java": "st", "javascript": "res", "python": "cursor"}[language]
    receiver_uses = uses(graph, receiver)
    assert receiver_uses
    # ...and it is linked to the parameter definition on line 1.
    assert def_of_use(graph, receiver_uses[0])["start_line"] == 1


PARAMS = {
    "c": "int f(int a, char *b, int c[]) { return a + *b + c[0]; }",
    "cpp": "int f(int a, char *b, int &c) { return a + *b + c; }",
    "java": "class A { int f(int a, String b, int... c) { return a + b.length() + c[0]; } }",
    "javascript": "function f(a, b = 1, ...c) { return a + b + c[0]; }",
    "python": "def f(a, b=1, *c, **kw):\n    return a + b + c[0] + len(kw)\n",
}


@pytest.mark.parametrize("language", LANGUAGES)
def test_parameters_are_definitions(language):
    graph = dfg_for(language, PARAMS[language])
    for name in ("a", "b", "c"):
        assert defs(graph, name), f"{language}: parameter {name} not defined"
        assert all(def_of_use(graph, u) is not None for u in uses(graph, name)), name


@pytest.mark.parametrize(
    "language, code",
    [
        ("c", "int f() {\n int x = 1;\n x = 2;\n return x;\n}"),
        ("cpp", "int f() {\n int x = 1;\n x = 2;\n return x;\n}"),
        ("java", "class A { int f() {\n int x = 1;\n x = 2;\n return x;\n} }"),
        ("javascript", "function f() {\n let x = 1;\n x = 2;\n return x;\n}"),
        ("python", "def f():\n x = 1\n x = 2\n return x\n"),
    ],
)
def test_use_links_to_latest_definition(language, code):
    graph = dfg_for(language, code)
    assert flows(graph, "x") == [(3, 4)]


@pytest.mark.parametrize(
    "language, code",
    [
        ("c", "int f(int x) {\n x += 1;\n return x;\n}"),
        ("java", "class A { int f(int x) {\n x += 1;\n return x;\n} }"),
        ("javascript", "function f(x) {\n x += 1;\n return x;\n}"),
        ("python", "def f(x):\n x += 1\n return x\n"),
    ],
)
def test_compound_assignment_reads_then_writes(language, code):
    graph = dfg_for(language, code)
    # The read of x on line 2 comes from the parameter; the return reads line 2.
    assert sorted(flows(graph, "x")) == [(1, 2), (2, 3)]


@pytest.mark.parametrize("language", ["c", "cpp", "java", "javascript"])
def test_increment_is_use_and_def(language):
    head = {"java": "class A { int f(int i) {", "javascript": "function f(i) {"}.get(language, "int f(int i) {")
    tail = "} }" if language == "java" else "}"
    graph = dfg_for(language, f"{head}\n i++;\n return i;\n{tail}")
    assert sorted(flows(graph, "i")) == [(1, 2), (2, 3)]


def test_self_referencing_declaration_reads_before_binding():
    graph = dfg_for("c", "int f(int x) {\n int y = x + 1;\n int x2 = y;\n return x2;\n}")
    assert (1, 2) in flows(graph, "x")
    assert (2, 3) in flows(graph, "y")


@pytest.mark.parametrize(
    "language, code, variable",
    [
        ("python", "def f(xs):\n for x in xs:\n  print(x)\n", "x"),
        ("javascript", "function f(xs) {\n for (const x of xs) {\n  log(x);\n }\n}", "x"),
        ("java", "class A { void f(int[] xs) {\n for (int x : xs) {\n  log(x);\n }\n} }", "x"),
    ],
)
def test_range_loop_variable_is_defined(language, code, variable):
    graph = dfg_for(language, code)
    assert (2, 3) in flows(graph, variable)
    assert (1, 2) in flows(graph, "xs")


def test_python_tuple_assignment_binds_every_name():
    graph = dfg_for("python", "def f(p):\n a, b = p\n return a + b\n")
    assert (2, 3) in flows(graph, "a")
    assert (2, 3) in flows(graph, "b")


def test_javascript_destructuring_binds_names():
    graph = dfg_for("javascript", "function f(o) {\n const { a, b } = o;\n const [c] = o;\n return a + b + c;\n}")
    for name in ("a", "b", "c"):
        assert defs(graph, name), name


def test_c_pointer_and_array_declarators():
    graph = dfg_for("c", "void f(int n) {\n char buf[n];\n char *p = buf;\n use(p);\n}")
    assert defs(graph, "buf") and defs(graph, "p")
    assert (1, 2) in flows(graph, "n")  # array size reads n
    assert (2, 3) in flows(graph, "buf")
    assert (3, 4) in flows(graph, "p")


def test_subscript_and_attribute_targets_are_uses_not_definitions():
    graph = dfg_for("python", "def f(a, i, v):\n a[i] = v\n a.x = v\n")
    assert len(defs(graph, "a")) == 1  # only the parameter
    assert len(uses(graph, "a")) == 2
    assert "x" not in variables(graph)


def test_python_keyword_argument_name_is_not_a_use():
    graph = dfg_for("python", "def f(v):\n g(timeout=v)\n")
    assert "timeout" not in variables(graph)
    assert (1, 2) in flows(graph, "v")


def test_functions_do_not_share_definitions():
    graph = dfg_for("python", "def a():\n x = 1\n return x\n\ndef b():\n return x\n")
    use_in_b = [u for u in uses(graph, "x") if u["start_line"] == 6][0]
    assert def_of_use(graph, use_in_b) is None


def test_nested_function_sees_enclosing_scope():
    graph = dfg_for("javascript", "function f() {\n const k = 1;\n return () => k;\n}")
    assert (2, 3) in flows(graph, "k")


def test_local_in_nested_function_does_not_leak_out():
    graph = dfg_for("python", "def f():\n def g():\n  y = 1\n return y\n")
    use_y = uses(graph, "y")[0]
    assert def_of_use(graph, use_y) is None


def test_module_level_python_script_flow():
    graph = dfg_for("python", "import os\nuser = input()\nos.system(user)\n")
    assert (2, 3) in flows(graph, "user")
    assert "system" not in variables(graph)
    assert "os" not in {n["variable"] for n in graph["nodes"] if n["type"] == "DEF"}


def test_strings_and_types_are_not_variables():
    graph = dfg_for("java", 'class A { void f() { String s = "x y z"; Foo t = new Foo(); } }')
    assert variables(graph) == {"s", "t"}


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_edge_is_def_to_use_of_same_variable(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language] + "\n" if language != "java" else SOURCE_TO_SINK[language])
    for edge in graph["edges"]:
        source, target = graph["nodes"][edge["source"]], graph["nodes"][edge["target"]]
        assert edge["type"] == "DEF_USE"
        assert source["type"] == "DEF" and target["type"] == "USE"
        assert source["variable"] == target["variable"]
        assert source["start_byte"] <= target["start_byte"]


@pytest.mark.parametrize("language", LANGUAGES)
def test_malformed_source_does_not_raise(language):
    graph = dfg_for(language, "x = = ( ; def int {{ return")
    assert isinstance(graph["edges"], list)
