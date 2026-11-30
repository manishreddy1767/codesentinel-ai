"""
Per-language detection corpus for the full analyzer (rules + taint).

Each vulnerable sample must produce a finding with the expected CWE on the
expected line; each safe sample must produce none. The safe cases are the
point as much as the vulnerable ones: they pin known false positives that
were fixed (parameterized SQL reported as injection, constant markup
reported as XSS).

This is a regression corpus, not a benchmark. It shows which patterns each
language's detectors cover; it does not measure precision or recall on real
code. Real-data numbers for C/C++ are in reports/FINAL_EVALUATION.md.
"""

import pytest

from app.services.analyzer import analyze_code

# (language, name, code, expected CWE, expected line)
VULNERABLE = [
    # ---- C ------------------------------------------------------------
    ("c", "strcpy", "void f(char *s) {\n  char b[8];\n  strcpy(b, s);\n}", "CWE-120", 3),
    ("c", "gets", "int main(void) {\n  char b[8];\n  gets(b);\n  return 0;\n}", "CWE-242", 3),
    ("c", "format string", "void f(char *s) {\n  printf(s);\n}", "CWE-134", 2),
    ("c", "command injection", 'int main(void) {\n  char *c = getenv("X");\n  system(c);\n}', "CWE-78", 3),
    ("c", "hardcoded secret", 'const char *password = "hunter2hunter2";', "CWE-798", 1),
    ("c", "weak hash", "void f(void) {\n  MD5(d, n, out);\n}", "CWE-327", 2),
    # ---- C++ ----------------------------------------------------------
    ("cpp", "sprintf", "void f(char *s) {\n  char b[8];\n  sprintf(b, s);\n}", "CWE-120", 3),
    ("cpp", "strcat", "void f(char *s) {\n  char b[8];\n  strcat(b, s);\n}", "CWE-120", 3),
    ("cpp", "system", 'int main() {\n  std::string c = getenv("X");\n  system(c.c_str());\n}', "CWE-78", 3),
    # ---- Python -------------------------------------------------------
    ("python", "eval", "x = input()\neval(x)\n", "CWE-95", 2),
    ("python", "os.system", "import os\nu = input()\nos.system(u)\n", "CWE-78", 3),
    ("python", "subprocess shell", "import subprocess\nu = input()\nsubprocess.call(u, shell=True)\n", "CWE-78", 3),
    ("python", "sql concat", 'u = input()\ncursor.execute("SELECT * FROM t WHERE id = " + u)\n', "CWE-89", 2),
    ("python", "sql f-string", 'u = input()\nq = f"SELECT * FROM t WHERE id = {u}"\ncursor.execute(q)\n', "CWE-89", 3),
    ("python", "sql % operator", 'u = input()\ncursor.execute("SELECT * FROM t WHERE id = %s" % u)\n', "CWE-89", 2),
    ("python", "pickle", "import pickle\ndata = input()\npickle.loads(data)\n", "CWE-502", 3),
    ("python", "yaml.load", 'import yaml\nyaml.load(open("f"))\n', "CWE-502", 2),
    ("python", "hardcoded key", 'API_KEY = "sk_live_abcdef1234567890"\n', "CWE-798", 1),
    ("python", "md5", 'import hashlib\nh = hashlib.md5(b"x")\n', "CWE-327", 2),
    ("python", "hashlib.new sha1", 'import hashlib\nh = hashlib.new("sha1")\n', "CWE-327", 2),
    # ---- JavaScript ---------------------------------------------------
    ("javascript", "eval", "const q = req.query.x;\neval(q);\n", "CWE-95", 2),
    ("javascript", "innerHTML", 'const q = req.query.x;\ndocument.getElementById("a").innerHTML = q;\n', "CWE-79", 2),
    ("javascript", "innerHTML template", "el.innerHTML = `<b>${name}</b>`;\n", "CWE-79", 1),
    ("javascript", "document.write", "document.write(location.hash);\n", "CWE-79", 1),
    ("javascript", "child_process", 'const { exec } = require("child_process");\nexec(req.query.cmd);\n', "CWE-78", 2),
    ("javascript", "sql concat", 'db.query("SELECT * FROM t WHERE id = " + req.query.id);\n', "CWE-89", 1),
    ("javascript", "md5", 'crypto.createHash("md5").update(x);\n', "CWE-327", 1),
    ("javascript", "hardcoded secret", 'const password = "hunter2hunter2";\n', "CWE-798", 1),
    # ---- Java ---------------------------------------------------------
    ("java", "Runtime.exec",
     'class A {\n  void f(HttpServletRequest r) throws Exception {\n    String c = r.getParameter("c");\n'
     "    Runtime.getRuntime().exec(c);\n  }\n}", "CWE-78", 4),
    ("java", "sql concat",
     'class A {\n  void f(Statement s, String id) throws Exception {\n'
     '    s.executeQuery("SELECT * FROM t WHERE id=" + id);\n  }\n}', "CWE-89", 3),
    ("java", "deserialization",
     "class A {\n  void f(InputStream in) throws Exception {\n"
     "    ObjectInputStream o = new ObjectInputStream(in);\n    o.readObject();\n  }\n}", "CWE-502", 3),
    ("java", "MessageDigest MD5",
     'class A {\n  void f() throws Exception {\n    MessageDigest.getInstance("MD5");\n  }\n}', "CWE-327", 3),
    ("java", "DES cipher",
     'class A {\n  void f() throws Exception {\n    Cipher.getInstance("DES/ECB/PKCS5Padding");\n  }\n}', "CWE-327", 3),
    ("java", "hardcoded secret", 'class A {\n  String password = "hunter2hunter2";\n}', "CWE-798", 2),
]

SAFE = [
    ("c", "pure arithmetic", "int add(int a, int b) { return a + b; }"),
    ("c", "printf literal format", 'void f(int n) { printf("%d\\n", n); }'),
    ("c", "bounded copy", "void f(char *s) { char b[8]; strncpy(b, s, sizeof(b) - 1); }"),
    ("cpp", "pure arithmetic", "int add(int a, int b) { return a + b; }"),
    ("python", "pure function", "def add(a, b):\n    return a + b\n"),
    ("python", "parameterized sql %s", 'u = input()\ncursor.execute("SELECT * FROM t WHERE id = %s", (u,))\n'),
    ("python", "parameterized sql ?", 'u = input()\ncursor.execute("SELECT * FROM t WHERE id = ?", [u])\n'),
    ("python", "yaml.safe_load", 'import yaml\nyaml.safe_load(open("f"))\n'),
    ("python", "yaml.load SafeLoader", 'import yaml\nyaml.load(open("f"), Loader=yaml.SafeLoader)\n'),
    ("python", "subprocess list", 'import subprocess\nsubprocess.run(["ls", "-l"])\n'),
    ("python", "sha256", 'import hashlib\nh = hashlib.sha256(b"x")\n'),
    ("javascript", "pure function", "function add(a, b) { return a + b; }\n"),
    ("javascript", "textContent", "el.textContent = req.query.x;\n"),
    ("javascript", "constant innerHTML", 'el.innerHTML = "<b>loading</b>";\n'),
    ("javascript", "innerHTML comparison", 'if (el.innerHTML === "") { show(); }\n'),
    ("javascript", "sha256", 'crypto.createHash("sha256").update(x);\n'),
    ("java", "pure method", "class A { int add(int a, int b) { return a + b; } }"),
    ("java", "prepared statement",
     'class A { void f(Connection c, String id) throws Exception {\n'
     '  PreparedStatement p = c.prepareStatement("SELECT * FROM t WHERE id=?");\n'
     "  p.setString(1, id);\n  p.executeQuery();\n} }"),
    ("java", "SHA-256", 'class A { void f() throws Exception { MessageDigest.getInstance("SHA-256"); } }'),
]


@pytest.mark.parametrize(
    "language, name, code, cwe, line",
    VULNERABLE,
    ids=[f"{lang}-{name}" for lang, name, *_ in VULNERABLE],
)
def test_vulnerable_sample_is_detected(language, name, code, cwe, line):
    findings = analyze_code(code, language)["vulnerabilities"]
    hits = [(f.get("cwe"), f.get("line")) for f in findings]
    assert (cwe, line) in hits, f"{language} {name}: expected {cwe}@{line}, got {hits}"


@pytest.mark.parametrize(
    "language, name, code",
    SAFE,
    ids=[f"{lang}-{name}" for lang, name, _ in SAFE],
)
def test_safe_sample_has_no_findings(language, name, code):
    findings = analyze_code(code, language)["vulnerabilities"]
    assert findings == [], f"{language} {name}: false positive {[(f['type'], f.get('cwe')) for f in findings]}"


def test_corpus_covers_every_supported_language():
    from app.language_registry import SUPPORTED_LANGUAGES

    assert {s[0] for s in VULNERABLE} == SUPPORTED_LANGUAGES
    assert {s[0] for s in SAFE} == SUPPORTED_LANGUAGES
