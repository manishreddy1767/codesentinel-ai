"""
DFG tests for TypeScript, Go, Rust, C#, PHP, Ruby, Kotlin and Swift.

The same flows `test_dfg_service.py` checks for the original five languages:
a value read from a source reaching the argument of a sink call, parameters
as definitions, compound assignment reading before writing, loop variables,
and names that must never be recorded as variables (callees, members, types).
"""

import pytest

from app.services.dfg_service import build_dfg
from app.services.parser_service import get_parser

NEW = ["typescript", "go", "rust", "csharp", "php", "ruby", "kotlin", "swift"]


def dfg_for(language, code):
    tree = get_parser(language, code).parse(code.encode("utf-8"))
    assert not tree.root_node.has_error, f"{language} sample does not parse:\n{code}"
    return build_dfg(tree.root_node)


def nodes(graph, kind, variable):
    return [n for n in graph["nodes"] if n["type"] == kind and n["variable"] == variable]


def def_of_use(graph, use_node):
    sources = [e["source"] for e in graph["edges"] if e["target"] == use_node["id"]]
    assert len(sources) <= 1, "a USE must link to at most one DEF"
    return graph["nodes"][sources[0]] if sources else None


def flows(graph, variable):
    pairs = []
    for use_node in nodes(graph, "USE", variable):
        definition = def_of_use(graph, use_node)
        if definition is not None:
            pairs.append((definition["start_line"], use_node["start_line"]))
    return pairs


def variables(graph):
    return {n["variable"] for n in graph["nodes"]}


# PHP variables carry their sigil.
def v(language, name):
    return f"${name}" if language == "php" else name


# ----------------------------------------------------------------------
# Source -> sink
# ----------------------------------------------------------------------

SOURCE_TO_SINK = {
    "typescript": "function f(res: Response): void {\n  const s: string = req.query.q;\n  res.send(s);\n}\n",
    "go": "package main\nfunc f(w Writer) {\n\ts := r.URL.Query().Get(\"q\")\n\tw.Write(s)\n}\n",
    "rust": "fn f(w: Writer) {\n    let s = read_input();\n    w.write(s);\n}\n",
    "csharp": "class A { void F(Db db) {\n    string s = Request.Query[\"q\"];\n    db.Execute(s);\n} }",
    "php": "<?php\nfunction f($db) {\n    $s = $_GET['q'];\n    $db->query($s);\n}\n",
    "ruby": "def f(db)\n  s = params[:q]\n  db.execute(s)\nend\n",
    "kotlin": "fun f(db: Db) {\n    val s = request.getParameter(\"q\")\n    db.execute(s)\n}\n",
    "swift": "func f(db: Db) {\n    let s = readLine()\n    db.execute(s)\n}\n",
}

# For Go the definition is on line 3 (line 1 is `package`).
SOURCE_LINE = {"go": 3, "php": 3}


@pytest.mark.parametrize("language", NEW)
def test_value_flows_from_source_to_sink_argument(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])

    line = SOURCE_LINE.get(language, 2)
    assert (line, line + 1) in flows(graph, v(language, "s")), (
        f"{language}: no DEF(s)@{line} -> USE(s)@{line + 1}; nodes: "
        f"{[(n['type'], n['variable'], n['start_line']) for n in graph['nodes']]}"
    )


@pytest.mark.parametrize("language", NEW)
def test_callee_member_and_type_names_are_not_variables(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])

    forbidden = {"send", "query", "q", "Get", "Query", "URL", "Write", "write", "read_input",
                 "Execute", "execute", "getParameter", "readLine",
                 "Response", "string", "Writer", "Db", "String", "params"}
    if language == "ruby":
        forbidden.discard("params")  # a method call or a local: Ruby cannot tell
    assert not forbidden & variables(graph), f"{language}: {forbidden & variables(graph)}"


@pytest.mark.parametrize("language", NEW)
def test_parameters_are_definitions(language):
    graph = dfg_for(language, SOURCE_TO_SINK[language])

    receiver = {"typescript": "res", "go": "w", "rust": "w", "csharp": "db", "php": "db",
                "ruby": "db", "kotlin": "db", "swift": "db"}[language]
    receiver = v(language, receiver)
    assert nodes(graph, "DEF", receiver), f"{language}: parameter {receiver} not defined"
    uses = nodes(graph, "USE", receiver)
    assert uses and all(def_of_use(graph, u) is not None for u in uses)


# ----------------------------------------------------------------------
# Assignments
# ----------------------------------------------------------------------

COMPOUND = {
    "typescript": "function f(n: number) {\n  let x = n;\n  x += 1;\n}",
    "go": "package main\nfunc f(n int) {\n\tx := n\n\tx += 1\n}",
    "rust": "fn f(n: i32) {\n    let mut x = n;\n    x += 1;\n}",
    "csharp": "class A { void F(int n) {\n    int x = n;\n    x += 1;\n} }",
    "php": "<?php function f($n) {\n    $x = $n;\n    $x .= 'a';\n}",
    "ruby": "def f(n)\n  x = n\n  x += 1\nend",
    "kotlin": "fun f(n: Int) {\n    var x = n\n    x += 1\n}",
    "swift": "func f(n: Int) {\n    var x = n\n    x += 1\n}",
}


@pytest.mark.parametrize("language", NEW)
def test_compound_assignment_reads_then_redefines(language):
    graph = dfg_for(language, COMPOUND[language])
    x = v(language, "x")

    assert len(nodes(graph, "DEF", x)) == 2, graph["nodes"]
    use = nodes(graph, "USE", x)
    assert len(use) == 1 and def_of_use(graph, use[0]) is not None


INCREMENT = {
    "typescript": "function f() {\n  let i = 0;\n  i++;\n  g(i);\n}",
    "go": "package main\nfunc f() {\n\ti := 0\n\ti++\n\tg(i)\n}",
    "csharp": "class A { void F() {\n    int i = 0;\n    i++;\n    G(i);\n} }",
    "php": "<?php function f() {\n    $i = 0;\n    $i++;\n    g($i);\n}",
    "kotlin": "fun f() {\n    var i = 0\n    i++\n    g(i)\n}",
}


@pytest.mark.parametrize("language", sorted(INCREMENT))
def test_increment_is_a_use_and_a_definition(language):
    graph = dfg_for(language, INCREMENT[language])
    i = v(language, "i")

    defs = nodes(graph, "DEF", i)
    assert len(defs) == 2
    last_use = max(nodes(graph, "USE", i), key=lambda n: n["start_byte"])
    assert def_of_use(graph, last_use)["id"] == defs[-1]["id"]


def test_negation_is_not_an_update():
    graph = dfg_for("csharp", "class A { void F(int n) {\n    int y = -n;\n    G(!b);\n} }")

    assert len(nodes(graph, "DEF", "n")) == 1  # the parameter only


DESTRUCTURE = {
    "typescript": "function f(o: any) {\n  const { a, b } = o;\n  g(a, b);\n}",
    "go": "package main\nfunc f() {\n\ta, b := pair()\n\tg(a, b)\n}",
    "rust": "fn f() {\n    let (a, b) = pair();\n    g(a, b);\n}",
    "ruby": "def f\n  a, b = pair()\n  g(a, b)\nend",
}


@pytest.mark.parametrize("language", sorted(DESTRUCTURE))
def test_destructuring_defines_every_name(language):
    graph = dfg_for(language, DESTRUCTURE[language])

    for name in ("a", "b"):
        assert nodes(graph, "DEF", name), f"{language}: {name} not defined"
        assert all(def_of_use(graph, u) is not None for u in nodes(graph, "USE", name))


# ----------------------------------------------------------------------
# Loops and closures
# ----------------------------------------------------------------------

RANGE = {
    "typescript": "function f(xs: number[]) {\n  for (const x of xs) {\n    g(x);\n  }\n}",
    "go": "package main\nfunc f(xs []int) {\n\tfor _, x := range xs {\n\t\tg(x)\n\t}\n}",
    "rust": "fn f(xs: Vec<i32>) {\n    for x in xs {\n        g(x);\n    }\n}",
    "csharp": "class A { void F(int[] xs) {\n    foreach (var x in xs) {\n        G(x);\n    }\n} }",
    "php": "<?php function f($xs) {\n    foreach ($xs as $x) {\n        g($x);\n    }\n}",
    "ruby": "def f(xs)\n  for x in xs\n    g(x)\n  end\nend",
    "kotlin": "fun f(xs: List<Int>) {\n    for (x in xs) {\n        g(x)\n    }\n}",
    "swift": "func f(xs: [Int]) {\n    for x in xs {\n        g(x)\n    }\n}",
}


@pytest.mark.parametrize("language", NEW)
def test_loop_variable_is_defined_from_the_iterable(language):
    graph = dfg_for(language, RANGE[language])
    x, xs = v(language, "x"), v(language, "xs")

    assert nodes(graph, "DEF", x), f"{language}: loop variable not defined"
    use_x = nodes(graph, "USE", x)
    assert use_x and def_of_use(graph, use_x[0]) is not None
    use_xs = nodes(graph, "USE", xs)
    assert use_xs and def_of_use(graph, use_xs[0]) is not None  # from the parameter


def test_php_foreach_key_value_defines_both():
    graph = dfg_for("php", "<?php foreach ($m as $k => $v) { g($k, $v); }")

    assert nodes(graph, "DEF", "$k") and nodes(graph, "DEF", "$v")


CLOSURE = {
    "typescript": "function f(n: number) {\n  const h = (y: number) => y + n;\n}",
    "go": "package main\nfunc f(n int) {\n\th := func(y int) int { return y + n }\n\t_ = h\n}",
    "rust": "fn f(n: i32) {\n    let h = |y: i32| y + n;\n}",
    "csharp": "class A { void F(int n) {\n    Func<int,int> h = y => y + n;\n} }",
    "php": "<?php function f($n) {\n    $h = fn($y) => $y + $n;\n}",
    "ruby": "def f(n)\n  [1].each { |y| g(y + n) }\nend",
    "kotlin": "fun f(n: Int) {\n    val h = { y: Int -> y + n }\n}",
    "swift": "func f(n: Int) {\n    let h = { (y: Int) -> Int in y + n }\n}",
}


@pytest.mark.parametrize("language", NEW)
def test_closure_parameter_is_local_and_sees_the_outer_scope(language):
    graph = dfg_for(language, CLOSURE[language])
    y, n = v(language, "y"), v(language, "n")

    assert nodes(graph, "DEF", y), f"{language}: closure parameter not defined"
    use_n = nodes(graph, "USE", n)
    assert use_n and def_of_use(graph, use_n[0]) is not None, f"{language}: outer n not linked"


def test_function_scopes_do_not_leak():
    graph = dfg_for("go", "package main\nfunc a() {\n\tx := 1\n\t_ = x\n}\nfunc b() {\n\tg(x)\n}\n")

    late = [u for u in nodes(graph, "USE", "x") if u["start_line"] == 7]
    assert late and def_of_use(graph, late[0]) is None


def test_kotlin_keywords_are_not_variables():
    graph = dfg_for("kotlin", "fun f() {\n    while (true) { break }\n    val x = null\n}")

    assert not {"true", "break", "null"} & variables(graph)


def test_rust_macro_arguments_are_uses_but_the_macro_name_is_not():
    graph = dfg_for("rust", "fn f() {\n    let s = 1;\n    println!(\"{}\", s);\n}")

    assert "println" not in variables(graph)
    assert (2, 3) in flows(graph, "s")


def test_csharp_type_names_are_not_variables():
    graph = dfg_for("csharp", "class A { void F() {\n    List<Item> xs = new List<Item>();\n    Item i = (Item) o;\n} }")

    assert not {"List", "Item"} & variables(graph)
