"""Sanitizer awareness (app/services/sanitizers.py)."""

import pytest

from app.services.sanitizers import is_sanitized
from app.services.taint_service import detect_taint_flows
from app.services.vulnerability_service import detect_vulnerabilities


@pytest.mark.parametrize("cwe, line", [
    ("CWE-79", "echo htmlspecialchars($name, ENT_QUOTES);"),
    ("CWE-79", "el.innerHTML = DOMPurify.sanitize(html);"),
    ("CWE-79", "<%= h(user.name) %>"),
    ("CWE-89", '$db->query("SELECT * FROM t WHERE id = " . intval($id));'),
    ("CWE-89", '$db->query("SELECT * FROM t WHERE id = " . (int)$id);'),
    ("CWE-89", "cursor.execute(query % connection.quote(name))"),
    ("CWE-78", "system('ls ' . escapeshellarg($d));"),
    ("CWE-78", "os.system('ls ' + shlex.quote(u))"),
])
def test_recognised_sanitizers(cwe, line):
    assert is_sanitized(cwe, line)


@pytest.mark.parametrize("cwe, line", [
    ("CWE-79", "echo $name;"),
    ("CWE-79", "echo htmlspecialchars_decode($name);"),     # the opposite of escaping
    ("CWE-89", '$db->query("SELECT * FROM t WHERE id = " . $id);'),
    ("CWE-78", "system('ls ' . escapeshellarg_wrapper($d));"),
    ("CWE-78", "system('ls ' . $d); // escapeshellarg is not called"),
    ("CWE-95", "eval(escapeshellarg($x));"),                 # wrong kind of sanitizer
    (None, "anything"),
])
def test_not_sanitized(cwe, line):
    assert not is_sanitized(cwe, line)


def test_sanitizer_for_another_weakness_does_not_hide_a_finding():
    # intval() makes the SQL safe, not the HTML: the XSS is still reported.
    findings = detect_vulnerabilities("<?php\necho intval($n) . $name;\n", "php")

    assert "CWE-79" in {f["cwe"] for f in findings}


def test_taint_sink_with_sanitized_argument_is_not_reported():
    code = "<?php\n$c = $_GET['c'];\nsystem('ls ' . escapeshellarg($c));\n"

    assert [f for f in detect_taint_flows(code, "php") if f["cwe"] == "CWE-78"] == []
    assert detect_taint_flows("<?php\n$c = $_GET['c'];\nsystem('ls ' . $c);\n", "php")
