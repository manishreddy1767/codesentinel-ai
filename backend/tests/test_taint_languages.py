"""
Taint-engine details for the languages added on 30 Nov: string masking that
keeps each language's interpolation visible, SQL sinks whose query is not the
first argument, Ruby calls without parentheses, and seeded superglobals.
"""

import pytest

from app.services.taint_service import detect_taint_flows, mask_string_literals


@pytest.mark.parametrize(
    "language, line, visible, hidden",
    [
        ("ruby", 'system("cat #{f} WHERE")', "#{f}", "WHERE"),
        ("php", 'q("SELECT $id FROM t")', "$id", "SELECT"),
        ("php", 'q("SELECT {$row->id} FROM t")', "{$row->id}", "SELECT"),
        ("kotlin", 'q("SELECT $id FROM t")', "$id", "SELECT"),
        ("kotlin", 'q("SELECT ${user.id} FROM t")', "${user.id}", "SELECT"),
        ("swift", 'q("SELECT \\(id) FROM t")', "\\(id)", "SELECT"),
        ("swift", 'q("SELECT \\(f(a, b)) FROM t")', "\\(f(a, b))", "SELECT"),
        ("csharp", 'q($"SELECT {id} FROM t")', "{id}", "SELECT"),
    ],
)
def test_interpolation_stays_visible_and_text_is_masked(language, line, visible, hidden):
    masked = mask_string_literals(line, language)

    assert len(masked) == len(line)
    assert visible in masked
    assert hidden not in masked


@pytest.mark.parametrize(
    "language, line",
    [
        ("ruby", "q('SELECT #{id}')"),       # single quotes do not interpolate
        ("php", "q('SELECT $id')"),
        ("csharp", 'q("SELECT {id}")'),      # no $ prefix
        ("go", 'q("SELECT $id")'),           # Go has no interpolation
    ],
)
def test_non_interpolating_strings_are_fully_masked(language, line):
    masked = mask_string_literals(line, language)

    assert "id" not in masked.replace("q(", "")


def test_php_mysqli_query_checks_the_query_argument_not_the_connection():
    flagged = detect_taint_flows("<?php\n$conn = $_GET['db'];\nmysqli_query($conn, 'SELECT 1');\n", "php")
    assert flagged == []

    flagged = detect_taint_flows("<?php\n$q = $_GET['q'];\nmysqli_query($conn, $q);\n", "php")
    assert [(f["cwe"], f["line"]) for f in flagged] == [("CWE-89", 3)]


def test_swift_sqlite3_exec_checks_the_second_argument():
    code = 'func f() {\n    let id = readLine()!\n    sqlite3_exec(db, "SELECT \\(id)", nil, nil, nil)\n}\n'
    flagged = detect_taint_flows(code, "swift")

    assert [(f["cwe"], f["line"]) for f in flagged] == [("CWE-89", 3)]


def test_ruby_bare_call_sink():
    flagged = detect_taint_flows('f = params[:f]\nsystem "cat #{f}"\n', "ruby")

    assert [(f["sink"], f["line"]) for f in flagged] == [("system", 2)]


def test_ruby_method_named_like_a_sink_is_not_a_bare_call():
    flagged = detect_taint_flows("f = params[:f]\nlogger.system f\n", "ruby")

    assert flagged == []


def test_php_superglobal_is_tainted_without_an_assignment():
    flagged = detect_taint_flows("<?php\npassthru($_REQUEST['c']);\n", "php")

    assert [f["cwe"] for f in flagged] == ["CWE-78"]


def test_sanitizer_clears_taint_in_new_languages():
    code = "<?php\n$c = $_GET['c'];\n$s = escape($c);\nsystem($s);\n"

    assert detect_taint_flows(code, "php") == []


def test_go_short_declaration_propagates_taint():
    code = ('package main\nfunc h(r *http.Request) {\n\tc := r.FormValue("c")\n'
            '\tcmd := "ls " + c\n\texec.Command("sh", "-c", cmd)\n}\n')
    flagged = detect_taint_flows(code, "go")

    assert [(f["source_variable"], f["line"]) for f in flagged] == [("cmd", 5)]


def test_kotlin_main_args_are_tainted():
    code = "fun main(args: Array<String>) {\n    Runtime.getRuntime().exec(args[0])\n}\n"
    flagged = detect_taint_flows(code, "kotlin")

    assert [f["cwe"] for f in flagged] == ["CWE-78"]


def test_typescript_uses_the_javascript_profile():
    flagged = detect_taint_flows("const q: string = req.query.x;\neval(q);\n", "typescript")

    assert [f["cwe"] for f in flagged] == ["CWE-95"]


# ---- Framework sources and XSS sinks (Phase 2) -------------------------


@pytest.mark.parametrize("language, code, line", [
    ("javascript", "const q = location.hash;\nel.innerHTML = q;\n", 2),
    ("javascript", "const v = $('#name').val();\n$('#out').html(v);\n", 2),
    ("javascript", "const b = req.body.bio;\nres.send(b);\n", 2),
    ("php", "<?php\n$name = $_GET['name'];\necho $name;\n", 3),
    ("php", "<?php\n$id = $request->input('id');\necho \"<b>$id</b>\";\n", 3),
    ("php", "<?php\n$t = GETPOST('title');\nprint $t;\n", 3),
    ("python", "q = request.GET.get('q')\nreturn HttpResponse(q)\n", 2),
    ("python", "n = self.get_argument('n')\nhtml = Markup(n)\n", 2),
    ("java", "class A { void f(@RequestParam String name, HttpServletResponse r) {\n"
             "  r.getWriter().print(name);\n} }", 2),
    ("go", 'package main\nfunc h(w http.ResponseWriter, r *http.Request) {\n\tn := r.FormValue("n")\n'
           '\tfmt.Fprintf(w, n)\n}\n', 4),
])
def test_tainted_value_reaching_an_html_sink_is_xss(language, code, line):
    flows = [(f["cwe"], f["line"]) for f in detect_taint_flows(code, language)]

    assert ("CWE-79", line) in flows, flows


@pytest.mark.parametrize("language, code", [
    ("php", "<?php\n$name = $_GET['name'];\necho htmlspecialchars($name, ENT_QUOTES);\n"),
    ("javascript", "const q = location.hash;\nel.textContent = q;\n"),
    ("javascript", "const q = location.hash;\nel.innerHTML = DOMPurify.sanitize(q);\n"),
    ("javascript", "const q = location.hash;\nif (el.innerHTML == q) { go(); }\n"),
    ("php", "<?php\n$name = $_GET['name'];\n$this->echo_count = 1;\n"),
])
def test_escaped_or_non_sink_uses_are_not_xss(language, code):
    assert [f for f in detect_taint_flows(code, language) if f["cwe"] == "CWE-79"] == []
