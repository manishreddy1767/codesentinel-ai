"""
CFG tests for TypeScript, Go, Rust, C#, PHP, Ruby, Kotlin and Swift.

Same structural expectations as `test_cfg_service.py` (which covers C, C++,
Java, JavaScript and Python), one sample per construct per language. Several
of these grammars expose no field names for conditions, bodies or loop
iterables, so a construct that silently falls back to an opaque statement
node fails here.
"""

from collections import Counter, deque

import pytest

from app.services.cfg_service import build_cfg
from app.services.parser_service import get_parser

NEW = ["typescript", "go", "rust", "csharp", "php", "ruby", "kotlin", "swift"]


def cfg_for(language, code):
    tree = get_parser(language, code).parse(code.encode("utf-8"))
    assert not tree.root_node.has_error, f"{language} sample does not parse:\n{code}"
    return build_cfg(tree.root_node)


def types(graph):
    return Counter(n["type"] for n in graph["nodes"])


def edge_types(graph):
    return Counter(e["type"] for e in graph["edges"])


def successors(graph, node_id):
    return [(e["target"], e["type"]) for e in graph["edges"] if e["source"] == node_id]


def node_of(graph, node_type):
    matches = [n for n in graph["nodes"] if n["type"] == node_type]
    assert matches, f"no {node_type} node in {types(graph)}"
    return matches[0]


def reachable(graph, start):
    seen, queue = {start}, deque([start])
    while queue:
        for target, _ in successors(graph, queue.popleft()):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def assert_well_formed(graph):
    ids = {n["id"] for n in graph["nodes"]}
    for edge in graph["edges"]:
        assert edge["source"] in ids and edge["target"] in ids
    entries = [n["id"] for n in graph["nodes"] if n["type"] in {"FUNCTION_ENTRY", "MODULE_ENTRY"}]
    assert entries, "no entry node"
    covered = set().union(*(reachable(graph, e) for e in entries))
    assert not ids - covered, f"unreachable nodes: {ids - covered}"


# One function per language wrapping a body. `{body}` is substituted.
FUNC = {
    "typescript": "function f(n: number): number {{\n{body}\n}}\n",
    "go": "package main\nfunc f(n int) int {{\n{body}\n}}\n",
    "rust": "fn f(n: i32) -> i32 {{\n{body}\n}}\n",
    "csharp": "class A {{ int F(int n) {{\n{body}\n}} }}\n",
    "php": "<?php\nfunction f($n) {{\n{body}\n}}\n",
    "ruby": "def f(n)\n{body}\nend\n",
    "kotlin": "fun f(n: Int): Int {{\n{body}\n}}\n",
    "swift": "func f(n: Int) -> Int {{\n{body}\n}}\n",
}


def fn(language, body):
    return FUNC[language].format(body=body)


# ----------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------

CALL = {
    "typescript": "g(n);", "go": "g(n)", "rust": "g(n);", "csharp": "G(n);",
    "php": "g($n);", "ruby": "g(n)", "kotlin": "g(n)", "swift": "g(n)",
}


@pytest.mark.parametrize("language", NEW)
def test_function_has_entry_and_exit(language):
    graph = cfg_for(language, fn(language, CALL[language]))

    entry, exit_node = node_of(graph, "FUNCTION_ENTRY"), node_of(graph, "FUNCTION_EXIT")
    assert exit_node["id"] in reachable(graph, entry["id"])
    assert len(graph["nodes"]) == 3  # entry, the call, exit
    assert_well_formed(graph)


# ----------------------------------------------------------------------
# if / else / else-if
# ----------------------------------------------------------------------

IF_ELSE = {
    "typescript": "if (n > 1) { a(); } else { b(); }",
    "go": "if n > 1 { a() } else { b() }",
    "rust": "if n > 1 { a(); } else { b(); }",
    "csharp": "if (n > 1) { A(); } else { B(); }",
    "php": "if ($n > 1) { a(); } else { b(); }",
    "ruby": "if n > 1\n  a()\nelse\n  b()\nend",
    "kotlin": "if (n > 1) { a() } else { b() }",
    "swift": "if n > 1 { a() } else { b() }",
}


@pytest.mark.parametrize("language", NEW)
def test_if_else_has_both_branches_and_merges(language):
    graph = cfg_for(language, fn(language, IF_ELSE[language]))

    condition = node_of(graph, "IF_CONDITION")
    out = Counter(t for _, t in successors(graph, condition["id"]))
    assert out == {"CFG_TRUE": 1, "CFG_FALSE": 1}
    merge = node_of(graph, "IF_MERGE")
    assert len([e for e in graph["edges"] if e["target"] == merge["id"]]) == 2
    assert_well_formed(graph)


ELSE_IF = {
    "typescript": "if (n > 1) { a(); } else if (n < 0) { b(); } else { c(); }",
    "go": "if n > 1 { a() } else if n < 0 { b() } else { c() }",
    "rust": "if n > 1 { a(); } else if n < 0 { b(); } else { c(); }",
    "csharp": "if (n > 1) { A(); } else if (n < 0) { B(); } else { C(); }",
    "php": "if ($n > 1) { a(); } elseif ($n < 0) { b(); } else { c(); }",
    "ruby": "if n > 1\n  a()\nelsif n < 0\n  b()\nelse\n  c()\nend",
    "kotlin": "if (n > 1) { a() } else if (n < 0) { b() } else { c() }",
    "swift": "if n > 1 { a() } else if n < 0 { b() } else { c() }",
}


@pytest.mark.parametrize("language", NEW)
def test_else_if_chain_has_two_conditions_and_three_branches(language):
    graph = cfg_for(language, fn(language, ELSE_IF[language]))

    assert types(graph)["IF_CONDITION"] == 2
    calls = [n for n in graph["nodes"] if n["text"].lower().startswith(("a(", "b(", "c("))]
    assert len(calls) == 3, [n["text"] for n in graph["nodes"]]
    assert_well_formed(graph)


@pytest.mark.parametrize("language", ["ruby"])
def test_ruby_unless_and_modifier_if(language):
    graph = cfg_for(language, fn(language, "unless n > 1\n  a()\nend\nb() if n == 0"))

    assert types(graph)["IF_CONDITION"] == 2
    assert_well_formed(graph)


def test_swift_guard_false_branch_must_exit():
    graph = cfg_for("swift", fn("swift", "guard n > 0 else { return 0 }\ng(n)"))

    condition = node_of(graph, "IF_CONDITION")
    false_target = next(t for t, kind in successors(graph, condition["id"]) if kind == "CFG_FALSE")
    returned = graph["nodes"][false_target]
    assert returned["text"].startswith("return")
    assert edge_types(graph)["CFG_RETURN"] == 1
    assert_well_formed(graph)


# ----------------------------------------------------------------------
# Loops
# ----------------------------------------------------------------------

WHILE = {
    "typescript": "while (n > 0) { n--; }",
    "go": "for n > 0 { n-- }",
    "rust": "while n > 0 { n -= 1; }",
    "csharp": "while (n > 0) { n--; }",
    "php": "while ($n > 0) { $n--; }",
    "ruby": "while n > 0\n  n -= 1\nend",
    "kotlin": "while (n > 0) { n-- }",
    "swift": "while n > 0 { n -= 1 }",
}


@pytest.mark.parametrize("language", NEW)
def test_while_loop_has_back_edge_and_exit(language):
    graph = cfg_for(language, fn(language, WHILE[language]))

    condition = node_of(graph, "WHILE_CONDITION")
    assert "n" in condition["text"]
    out = Counter(t for _, t in successors(graph, condition["id"]))
    assert out == {"CFG_TRUE": 1, "CFG_FALSE": 1}
    assert edge_types(graph)["CFG_LOOP_BACK"] == 1
    node_of(graph, "WHILE_EXIT")
    assert_well_formed(graph)


BREAK_IN_LOOP = {
    "typescript": "while (n > 0) { if (n == 3) { break; } n--; }",
    "go": "for n > 0 { if n == 3 { break }; n-- }",
    "rust": "while n > 0 { if n == 3 { break; } n -= 1; }",
    "csharp": "while (n > 0) { if (n == 3) { break; } n--; }",
    "php": "while ($n > 0) { if ($n == 3) { break; } $n--; }",
    "ruby": "while n > 0\n  break if n == 3\n  n -= 1\nend",
    "kotlin": "while (n > 0) { if (n == 3) { break }\n n-- }",
    "swift": "while n > 0 { if n == 3 { break }; n -= 1 }",
}


@pytest.mark.parametrize("language", NEW)
def test_break_goes_to_loop_exit(language):
    graph = cfg_for(language, fn(language, BREAK_IN_LOOP[language]))

    brk = node_of(graph, "BREAK")
    loop_exit = node_of(graph, "WHILE_EXIT")
    assert (loop_exit["id"], "CFG_BREAK") in successors(graph, brk["id"])
    assert_well_formed(graph)


CONTINUE_IN_LOOP = {
    "typescript": "while (n > 0) { n--; continue; }",
    "go": "for n > 0 { n--; continue }",
    "rust": "while n > 0 { n -= 1; continue; }",
    "csharp": "while (n > 0) { n--; continue; }",
    "php": "while ($n > 0) { $n--; continue; }",
    "ruby": "while n > 0\n  n -= 1\n  next\nend",
    "kotlin": "while (n > 0) { n--\n continue }",
    "swift": "while n > 0 { n -= 1; continue }",
}


@pytest.mark.parametrize("language", NEW)
def test_continue_goes_back_to_condition(language):
    graph = cfg_for(language, fn(language, CONTINUE_IN_LOOP[language]))

    cont = node_of(graph, "CONTINUE")
    condition = node_of(graph, "WHILE_CONDITION")
    assert (condition["id"], "CFG_CONTINUE") in successors(graph, cont["id"])
    assert_well_formed(graph)


C_FOR = {
    "typescript": "for (let i = 0; i < n; i++) { g(i); }",
    "go": "for i := 0; i < n; i++ { g(i) }",
    "csharp": "for (int i = 0; i < n; i++) { G(i); }",
    "php": "for ($i = 0; $i < $n; $i++) { g($i); }",
}


@pytest.mark.parametrize("language", sorted(C_FOR))
def test_c_style_for_loop(language):
    graph = cfg_for(language, fn(language, C_FOR[language]))

    for kind in ("FOR_INITIALIZER", "FOR_CONDITION", "FOR_UPDATE", "FOR_EXIT"):
        node_of(graph, kind)
    update = node_of(graph, "FOR_UPDATE")
    condition = node_of(graph, "FOR_CONDITION")
    assert (condition["id"], "CFG_LOOP_BACK") in successors(graph, update["id"])
    assert_well_formed(graph)


INFINITE = {
    "go": "for { g(n) }",
    "rust": "loop { g(n); }",
}


@pytest.mark.parametrize("language", sorted(INFINITE))
def test_infinite_loop_without_break_has_no_fallthrough(language):
    graph = cfg_for(language, fn(language, INFINITE[language]))

    exit_node = node_of(graph, "FUNCTION_EXIT")
    assert not [e for e in graph["edges"] if e["target"] == exit_node["id"]]
    assert edge_types(graph)["CFG_LOOP_BACK"] == 1


def test_rust_loop_with_break_exits():
    graph = cfg_for("rust", fn("rust", "loop { if n > 3 { break; } g(n); }\nn"))

    loop_exit = node_of(graph, "WHILE_EXIT")
    assert loop_exit["id"] in reachable(graph, node_of(graph, "BREAK")["id"])
    assert_well_formed(graph)


RANGE_FOR = {
    "typescript": "for (const x of xs) { g(x); }",
    "go": "for _, x := range xs { g(x) }",
    "rust": "for x in xs.iter() { g(x); }",
    "csharp": "foreach (var x in xs) { G(x); }",
    "php": "foreach ($xs as $x) { g($x); }",
    "ruby": "for x in xs\n  g(x)\nend",
    "kotlin": "for (x in xs) { g(x) }",
    "swift": "for x in xs { g(x) }",
}


@pytest.mark.parametrize("language", NEW)
def test_range_for_loop_iterates_the_collection(language):
    graph = cfg_for(language, fn(language, RANGE_FOR[language]))

    condition = node_of(graph, "FOR_CONDITION")
    assert "xs" in condition["text"]
    assert edge_types(graph)["CFG_LOOP_BACK"] == 1
    node_of(graph, "FOR_EXIT")
    assert_well_formed(graph)


DO_WHILE = {
    "typescript": "do { n--; } while (n > 0);",
    "csharp": "do { n--; } while (n > 0);",
    "php": "do { $n--; } while ($n > 0);",
    "kotlin": "do { n-- } while (n > 0)",
    "swift": "repeat { n -= 1 } while n > 0",
}


@pytest.mark.parametrize("language", sorted(DO_WHILE))
def test_do_while_runs_body_first(language):
    graph = cfg_for(language, fn(language, DO_WHILE[language]))

    entry = node_of(graph, "FUNCTION_ENTRY")
    first = successors(graph, entry["id"])[0][0]
    assert graph["nodes"][first]["type"] != "DO_CONDITION"
    condition = node_of(graph, "DO_CONDITION")
    assert (first, "CFG_LOOP_BACK") in successors(graph, condition["id"])
    assert_well_formed(graph)


# ----------------------------------------------------------------------
# Jumps
# ----------------------------------------------------------------------

RETURN_THEN_DEAD = {
    "typescript": "return n;\ng(n);",
    "go": "return n\ng(n)",
    "rust": "return n;\ng(n);",
    "csharp": "return n;\nG(n);",
    "php": "return $n;\ng($n);",
    "ruby": "return n\ng(n)",
    "kotlin": "return n\ng(n)",
    "swift": "return n\ng(n)",
}


@pytest.mark.parametrize("language", NEW)
def test_return_edges_to_exit_and_drops_unreachable_code(language):
    graph = cfg_for(language, fn(language, RETURN_THEN_DEAD[language]))

    assert edge_types(graph)["CFG_RETURN"] == 1
    assert not [n for n in graph["nodes"] if n["text"].lower().startswith("g(")]
    assert_well_formed(graph)


THROW = {
    "typescript": "throw new Error('x');",
    "go": "panic(\"x\")",
    "rust": "return Err(n);",
    "csharp": "throw new Exception(\"x\");",
    "php": "throw new Exception('x');",
    "ruby": "raise 'x'",
    "kotlin": "throw Exception(\"x\")",
    "swift": "throw E.bad",
}


@pytest.mark.parametrize("language", NEW)
def test_throw_or_early_return_leaves_the_function(language):
    graph = cfg_for(language, fn(language, THROW[language] + "\n" + CALL[language]))

    kinds = edge_types(graph)
    assert kinds["CFG_THROW"] + kinds["CFG_RETURN"] == 1
    assert not [n for n in graph["nodes"] if n["text"].lower().startswith("g(")]
    assert_well_formed(graph)


TRY = {
    "typescript": "try { a(); } catch (e) { b(); } finally { c(); }",
    "csharp": "try { A(); } catch (Exception e) { B(); } finally { C(); }",
    "php": "try { a(); } catch (Exception $e) { b(); } finally { c(); }",
    "ruby": "begin\n  a()\nrescue StandardError => e\n  b()\nensure\n  c()\nend",
    "kotlin": "try { a() } catch (e: Exception) { b() } finally { c() }",
}


@pytest.mark.parametrize("language", sorted(TRY))
def test_try_catch_finally(language):
    graph = cfg_for(language, fn(language, TRY[language]))

    try_node = node_of(graph, "TRY")
    out = Counter(t for _, t in successors(graph, try_node["id"]))
    assert out["CFG_EXCEPTION"] == 1
    finally_call = next(n for n in graph["nodes"] if n["text"].lower().startswith("c("))
    # Both the normal and the exceptional path run the finally block.
    assert finally_call["id"] in reachable(graph, try_node["id"])
    merge = node_of(graph, "TRY_MERGE")
    assert len([e for e in graph["edges"] if e["target"] == merge["id"]]) == 2
    assert_well_formed(graph)


def test_swift_do_catch_is_a_try():
    graph = cfg_for("swift", fn("swift", "do { try a() } catch { b() }"))

    try_node = node_of(graph, "TRY")
    assert Counter(t for _, t in successors(graph, try_node["id"]))["CFG_EXCEPTION"] == 1
    assert_well_formed(graph)


# ----------------------------------------------------------------------
# Function shapes and scripts
# ----------------------------------------------------------------------

CLOSURES = {
    "typescript": "const h = (x: number) => x * 2;",
    "go": "package main\nfunc f() { h := func(x int) int { return x }; h(1) }",
    "rust": "fn f() { let h = |x: i32| x + 1; h(1); }",
    "csharp": "class A { void F() { Func<int,int> h = x => x + 1; } }",
    "php": "<?php $h = fn($x) => $x + 1;",
    "ruby": "def f\n  [1].each do |x|\n    g(x)\n  end\nend",
    "kotlin": "fun f() { val h = { x: Int -> x + 1 } }",
    "swift": "func f() { let h = { (x: Int) -> Int in x + 1 } }",
}


@pytest.mark.parametrize("language", NEW)
def test_closures_get_their_own_graph(language):
    graph = cfg_for(language, CLOSURES[language])

    assert types(graph)["FUNCTION_ENTRY"] >= 1
    assert_well_formed(graph)


METHODS = {
    "typescript": "class A { m(x: number) { return x; } }",
    "go": "package main\ntype S struct{}\nfunc (s *S) M(x int) int { return x }",
    "rust": "struct S;\nimpl S { fn m(&self, x: i32) -> i32 { x } }",
    "csharp": "class A { A(int x) { G(x); } int M(int x) { return x; } }",
    "php": "<?php class A { function m($x) { return $x; } }",
    "ruby": "class A\n  def m(x)\n    x\n  end\n  def self.n\n    1\n  end\nend",
    # tree-sitter-kotlin 1.1.0 needs a newline before a member in a class body.
    "kotlin": "class A {\n  fun m(x: Int): Int { return x }\n}",
    "swift": "class A { init(x: Int) { g(x) }\n func m(x: Int) -> Int { return x } }",
}


@pytest.mark.parametrize("language", NEW)
def test_methods_are_found(language):
    graph = cfg_for(language, METHODS[language])

    expected = {"csharp": 2, "ruby": 2, "swift": 2}.get(language, 1)
    assert types(graph)["FUNCTION_ENTRY"] == expected
    assert_well_formed(graph)


SCRIPTS = {
    "php": "<?php\n$x = $_GET['a'];\necho $x;\n",
    "ruby": "x = gets\nputs x\n",
    "typescript": "const x = 1;\nconsole.log(x);\n",
}


@pytest.mark.parametrize("language", sorted(SCRIPTS))
def test_top_level_script_code_gets_a_module_graph(language):
    graph = cfg_for(language, SCRIPTS[language])

    node_of(graph, "MODULE_ENTRY")
    assert types(graph)["MODULE_EXIT"] == 1
    assert_well_formed(graph)


def test_go_and_rust_declarations_are_not_a_script():
    for language, code in (
        ("go", "package main\nimport \"fmt\"\nfunc main() { fmt.Println(1) }"),
        ("rust", "use std::io;\nfn main() { println!(\"x\"); }"),
    ):
        graph = cfg_for(language, code)
        assert "MODULE_ENTRY" not in types(graph)
        assert types(graph)["FUNCTION_ENTRY"] == 1


def test_php_snippet_without_open_tag_parses_as_code():
    graph = cfg_for("php", "function f($n) { if ($n) { return 1; } return 2; }")

    node_of(graph, "IF_CONDITION")
    assert edge_types(graph)["CFG_RETURN"] == 2


@pytest.mark.parametrize("language", NEW)
def test_malformed_source_does_not_raise(language):
    tree = get_parser(language, "f( {{ ]] if").parse(b"f( {{ ]] if")
    build_cfg(tree.root_node)


@pytest.mark.parametrize("language", NEW)
def test_nodes_carry_source_positions(language):
    graph = cfg_for(language, fn(language, IF_ELSE[language]))

    for node in graph["nodes"]:
        if node["type"] not in {"FUNCTION_EXIT", "IF_MERGE", "WHILE_EXIT", "FOR_EXIT",
                                "DO_EXIT", "TRY_MERGE", "MODULE_EXIT"}:
            assert node["start_line"] >= 1
