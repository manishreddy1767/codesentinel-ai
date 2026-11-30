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
Rules for Go, Rust, C#, PHP, Ruby, Kotlin and Swift live in
app/services/language_rules.py.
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
    # ---- TypeScript ---------------------------------------------------
    ("typescript", "eval", "const q: string = req.query.x;\neval(q);\n", "CWE-95", 2),
    ("typescript", "innerHTML", "const q = req.query.x;\nel.innerHTML = q;\n", "CWE-79", 2),
    ("typescript", "sql template", "const id: string = req.params.id;\ndb.query(`SELECT * FROM t WHERE id = ${id}`);\n", "CWE-89", 2),
    ("typescript", "child_process", 'import { exec } from "child_process";\nexec(req.query.cmd as string);\n', "CWE-78", 2),
    # ---- Go -----------------------------------------------------------
    ("go", "exec.Command taint",
     'package main\nfunc h(w http.ResponseWriter, r *http.Request) {\n\tc := r.URL.Query().Get("c")\n'
     '\texec.Command("sh", "-c", c).Run()\n}\n', "CWE-78", 4),
    ("go", "sql Sprintf",
     'package main\nfunc h(db *sql.DB, id string) {\n\tdb.Query(fmt.Sprintf("SELECT * FROM t WHERE id = %s", id))\n}\n',
     "CWE-89", 3),
    ("go", "sql concat taint",
     'package main\nfunc h(db *sql.DB, r *http.Request) {\n\tid := r.FormValue("id")\n'
     '\tq := "DELETE FROM t WHERE id = " + id\n\tdb.Exec(q)\n}\n', "CWE-89", 5),
    ("go", "template.HTML", "package main\nfunc h(s string) template.HTML {\n\treturn template.HTML(s)\n}\n", "CWE-79", 3),
    ("go", "printf variable format", "package main\nfunc h(s string) {\n\tfmt.Printf(s)\n}\n", "CWE-134", 3),
    ("go", "TLS verify off", "package main\nvar c = &tls.Config{InsecureSkipVerify: true}\n", "CWE-295", 2),
    ("go", "md5", "package main\nfunc h(b []byte) {\n\th := md5.New()\n\t_ = h\n}\n", "CWE-327", 3),
    ("go", "hardcoded secret", 'package main\nfunc h() {\n\tpassword := "hunter2hunter2"\n\t_ = password\n}\n', "CWE-798", 3),
    # ---- Rust ---------------------------------------------------------
    ("rust", "command taint",
     'fn main() {\n    let c = std::env::args().nth(1).unwrap();\n    Command::new("sh").arg("-c").arg(c).output();\n}\n',
     "CWE-78", 3),
    ("rust", "shell command", 'fn f() {\n    Command::new("sh");\n}\n', "CWE-78", 2),
    ("rust", "sql format!", 'fn f(conn: &Conn, id: &str) {\n    conn.execute(&format!("SELECT * FROM t WHERE id = {}", id), []);\n}\n',
     "CWE-89", 2),
    ("rust", "unsafe block", "fn f(p: *const u8) -> u8 {\n    unsafe { *p }\n}\n", "CWE-119", 2),
    ("rust", "transmute", "fn f(x: u32) -> f32 {\n    unsafe { std::mem::transmute::<u32, f32>(x) }\n}\n", "CWE-843", 2),
    ("rust", "md5", "fn f(d: &[u8]) {\n    let h = md5::compute(d);\n}\n", "CWE-327", 2),
    # ---- C# -----------------------------------------------------------
    ("csharp", "Process.Start taint",
     'class A {\n  void F() {\n    string c = Request.Query["c"];\n    Process.Start("cmd.exe", "/c " + c);\n  }\n}',
     "CWE-78", 4),
    ("csharp", "sql concat",
     'class A {\n  void F(SqlConnection conn, string id) {\n'
     '    var cmd = new SqlCommand("SELECT * FROM t WHERE id = " + id, conn);\n  }\n}', "CWE-89", 3),
    ("csharp", "sql interpolation",
     'class A {\n  void F(Db db, string id) {\n    db.Database.ExecuteSqlRaw($"DELETE FROM t WHERE id = {id}");\n  }\n}',
     "CWE-89", 3),
    ("csharp", "BinaryFormatter",
     "class A {\n  object F(Stream s) {\n    var f = new BinaryFormatter();\n    return f.Deserialize(s);\n  }\n}",
     "CWE-502", 3),
    ("csharp", "Html.Raw", "class A {\n  object F(string s) {\n    return Html.Raw(s);\n  }\n}", "CWE-79", 3),
    ("csharp", "MD5", "class A {\n  void F() {\n    var h = MD5.Create();\n  }\n}", "CWE-327", 3),
    ("csharp", "hardcoded secret", 'class A {\n  string password = "hunter2hunter2";\n}', "CWE-798", 2),
    # ---- PHP ----------------------------------------------------------
    ("php", "system superglobal", "<?php\nsystem($_GET['cmd']);\n", "CWE-78", 2),
    ("php", "shell_exec taint", "<?php\n$f = $_POST['f'];\n$out = shell_exec(\"cat \" . $f);\n", "CWE-78", 3),
    ("php", "sql interpolation",
     "<?php\n$id = $_GET['id'];\nmysqli_query($conn, \"SELECT * FROM t WHERE id = $id\");\n", "CWE-89", 3),
    ("php", "sql concat", "<?php\n$db->query(\"SELECT * FROM t WHERE id = \" . $id);\n", "CWE-89", 2),
    ("php", "eval", "<?php\neval($code);\n", "CWE-95", 2),
    ("php", "unserialize", "<?php\n$o = unserialize($_COOKIE['s']);\n", "CWE-502", 2),
    ("php", "dynamic include", "<?php\ninclude $_GET['page'];\n", "CWE-98", 2),
    ("php", "echo superglobal", "<?php\necho $_GET['name'];\n", "CWE-79", 2),
    ("php", "md5 password", "<?php\n$h = md5($password);\n", "CWE-327", 2),
    # ---- Ruby ---------------------------------------------------------
    ("ruby", "system interpolation", 'f = params[:f]\nsystem("cat #{f}")\n', "CWE-78", 2),
    ("ruby", "system without parens", 'f = params[:f]\nsystem "cat #{f}"\n', "CWE-78", 2),
    ("ruby", "backticks", "f = params[:f]\nout = `ls #{f}`\n", "CWE-78", 2),
    ("ruby", "sql interpolation", 'id = params[:id]\nUser.find_by_sql("SELECT * FROM users WHERE id = #{id}")\n', "CWE-89", 2),
    ("ruby", "eval", "code = params[:code]\neval(code)\n", "CWE-95", 2),
    ("ruby", "Marshal.load", "obj = Marshal.load(data)\n", "CWE-502", 1),
    ("ruby", "html_safe", "def show\n  @name.html_safe\nend\n", "CWE-79", 2),
    ("ruby", "md5", "h = Digest::MD5.hexdigest(s)\n", "CWE-327", 1),
    # ---- Kotlin -------------------------------------------------------
    ("kotlin", "Runtime.exec taint",
     'fun handle(request: HttpServletRequest) {\n    val c = request.getParameter("c")\n    Runtime.getRuntime().exec(c)\n}\n',
     "CWE-78", 3),
    ("kotlin", "sql template",
     'fun f(db: SQLiteDatabase, id: String) {\n    db.rawQuery("SELECT * FROM t WHERE id = $id", null)\n}\n', "CWE-89", 2),
    ("kotlin", "ObjectInputStream", "fun f(s: InputStream) {\n    val o = ObjectInputStream(s).readObject()\n}\n", "CWE-502", 2),
    ("kotlin", "MD5", 'fun f() {\n    MessageDigest.getInstance("MD5")\n}\n', "CWE-327", 2),
    ("kotlin", "hardcoded secret", 'val password: String = "hunter2hunter2"\n', "CWE-798", 1),
    # ---- Rules added from CrossVul fix patterns (30 Nov) ---------------
    ("php", "echo variable", "<?php\n$name = load_name();\necho $name;\n", "CWE-79", 3),
    ("php", "short echo tag", "<p><?= $comment ?></p>\n", "CWE-79", 1),
    ("ruby", "ActiveRecord interpolation", 'Folder.where("folders.name = \'#{name}\'").first\n', "CWE-89", 1),
    ("javascript", "jQuery html", "$('#title').html(note.Title);\n", "CWE-79", 1),
    ("python", "mark_safe on a value", "from django.utils.safestring import mark_safe\nhtml = mark_safe(user_bio)\n",
     "CWE-79", 2),
    # ---- Swift --------------------------------------------------------
    ("swift", "sqlite interpolation",
     'func f(db: OpaquePointer, id: String) {\n    sqlite3_exec(db, "DELETE FROM t WHERE id = \\(id)", nil, nil, nil)\n}\n',
     "CWE-89", 2),
    ("swift", "sqlite taint",
     'func f(db: OpaquePointer) {\n    let id = readLine()!\n    let q = "SELECT * FROM t WHERE id = " + id\n'
     '    sqlite3_exec(db, q, nil, nil, nil)\n}\n', "CWE-89", 4),
    ("swift", "Process", "func f() {\n    let p = Process()\n}\n", "CWE-78", 2),
    ("swift", "NSKeyedUnarchiver", "func f(d: Data) {\n    let o = NSKeyedUnarchiver.unarchiveObject(with: d)\n}\n", "CWE-502", 2),
    ("swift", "Insecure.MD5", "func f(d: Data) {\n    let h = Insecure.MD5.hash(data: d)\n}\n", "CWE-327", 2),
    ("swift", "hardcoded secret", 'let password = "hunter2hunter2"\n', "CWE-798", 1),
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
    # Words that are not SQL: these used to be reported as SQL injection.
    ("python", "dict.update with +", "entry.update(count=n + 1)\n"),
    ("python", "method named eval", "model.eval()\ncursor.exec(query)\n"),
    ("python", "variable named *_from", "total = start_from + offset\n"),
    ("javascript", "Selected in a template", "label.textContent = `Selected ${name}` + suffix;\n"),
    ("go", "English 'from' in a string", 'package main\nfunc h(s string) {\n\tlog.Printf("resumable from epoch " + s)\n}\n'),
    # The fixed forms from CrossVul: a sanitizer on the flagged line.
    ("php", "echo esc_html", "<?php\necho esc_html($title);\n"),
    ("php", "short echo htmlspecialchars", "<p><?= htmlspecialchars($comment, ENT_QUOTES) ?></p>\n"),
    ("php", "echo $this member", "<?php\necho $this->title;\n"),
    ("php", "intval in a query", '<?php\n$db->query("SELECT * FROM t WHERE id = " . intval($id));\n'),
    ("php", "int cast in a query", '<?php\n$db->query("SELECT * FROM t WHERE id = " . (int)$_GET["id"]);\n'),
    ("php", "escapeshellarg", "<?php\nsystem('ls ' . escapeshellarg($dir));\n"),
    ("ruby", "ActiveRecord hash condition", "Folder.where(name: name).first\n"),
    ("ruby", "ActiveRecord placeholder", 'Folder.where("folders.name = ?", name).first\n'),
    ("javascript", "jQuery text", "$('#title').text(note.Title);\n"),
    ("javascript", "jQuery html literal", "$('#title').html('<b>Loading</b>');\n"),
    ("javascript", "jQuery html escaped", "$('#title').html(escapeHtml(note.Title));\n"),
    ("python", "mark_safe on a literal", 'from django.utils.safestring import mark_safe\nhtml = mark_safe("<b>ok</b>")\n'),
    ("python", "shlex.quote", "import os, shlex\nu = input()\nos.system('ls ' + shlex.quote(u))\n"),
    ("typescript", "pure function", "function add(a: number, b: number): number { return a + b; }\n"),
    ("typescript", "type assertion", "const n = <number>value;\n"),
    ("typescript", "textContent", "el.textContent = req.query.x as string;\n"),
    ("go", "pure function", "package main\nfunc add(a, b int) int { return a + b }\n"),
    ("go", "parameterized sql", 'package main\nfunc h(db *sql.DB, id string) {\n\tdb.Query("SELECT * FROM t WHERE id = ?", id)\n}\n'),
    ("go", "printf constant format", 'package main\nfunc h(s string) {\n\tfmt.Printf("%s", s)\n}\n'),
    ("go", "sha256", "package main\nfunc h() {\n\th := sha256.New()\n\t_ = h\n}\n"),
    ("rust", "pure function", "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"),
    ("rust", "fixed command", 'fn f() {\n    Command::new("ls").arg("-l").output();\n}\n'),
    ("rust", "bound sql", 'fn f(conn: &Conn, id: &str) {\n    conn.execute("SELECT * FROM t WHERE id = ?1", [id]);\n}\n'),
    ("csharp", "pure method", "class A { int Add(int a, int b) { return a + b; } }"),
    ("csharp", "parameterized sql",
     'class A { void F(SqlConnection c, string id) {\n  var cmd = new SqlCommand("SELECT * FROM t WHERE id = @id", c);\n'
     '  cmd.Parameters.AddWithValue("@id", id);\n} }'),
    ("csharp", "SHA256", "class A { void F() { var h = SHA256.Create(); } }"),
    ("php", "pure function", "<?php\nfunction add($a, $b) { return $a + $b; }\n"),
    ("php", "prepared statement",
     "<?php\n$id = $_GET['id'];\n$st = $pdo->prepare(\"SELECT * FROM t WHERE id = ?\");\n$st->execute([$id]);\n"),
    ("php", "escaped output", "<?php\necho htmlspecialchars($name, ENT_QUOTES);\n"),
    ("ruby", "pure method", "def add(a, b)\n  a + b\nend\n"),
    ("ruby", "parameterized where", "id = params[:id]\nUser.where(id: id)\n"),
    ("ruby", "system argument list", 'system("ls", "-l")\n'),
    ("ruby", "safe yaml", "data = YAML.safe_load(text)\n"),
    ("kotlin", "pure function", "fun add(a: Int, b: Int): Int = a + b\n"),
    ("kotlin", "bound sql", 'fun f(db: SQLiteDatabase, id: String) {\n    db.rawQuery("SELECT * FROM t WHERE id = ?", arrayOf(id))\n}\n'),
    ("kotlin", "SHA-256", 'fun f() {\n    MessageDigest.getInstance("SHA-256")\n}\n'),
    ("swift", "pure function", "func add(a: Int, b: Int) -> Int {\n    return a + b\n}\n"),
    ("swift", "bound sqlite", 'func f(db: OpaquePointer) {\n    sqlite3_prepare_v2(db, "SELECT * FROM t WHERE id = ?", -1, &stmt, nil)\n}\n'),
    ("swift", "SHA256", "func f(d: Data) {\n    let h = SHA256.hash(data: d)\n}\n"),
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
