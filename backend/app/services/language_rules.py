"""
Detection rules and taint profiles for Go, Rust, C#, PHP, Ruby, Kotlin and
Swift. (TypeScript uses the JavaScript rules unchanged.)

Kept apart from `vulnerability_service.py` / `taint_service.py`, which hold
the original five languages, so each language's patterns can be read in one
place. Both services dispatch here by language.

Rules are line-level regular expressions, like the existing ones: they find
dangerous API *uses*. Taint profiles add the sources, the sinks, and how an
assignment looks, so the shared taint engine can follow a source to a sink.
Neither is a precision benchmark; `backend/tests/test_language_corpus.py`
pins what each one is expected to catch and not catch.
"""

from __future__ import annotations

TLS_SETTINGS = {
    "go": ("InsecureSkipVerify", r"\bInsecureSkipVerify\s*:\s*true\b"),
    "python": ("verify", r"\b(?:requests|httpx)\.\w+\s*\([^()]*?\bverify\s*=\s*False\b"),
    "javascript": ("rejectUnauthorized", r"\brejectUnauthorized\s*:\s*false\b"),
    "java": ("setHostnameVerifier", r"\bsetHostnameVerifier\s*\(\s*\([^()]*\)\s*->\s*true\s*\)"),
    "rust": ("danger_accept_invalid_certs", r"\bdanger_accept_invalid_certs\s*\(\s*true\s*\)"),
    "php": ("CURLOPT_SSL_VERIFYPEER", r"\bCURLOPT_SSL_VERIFYPEER\s*(?:,|=>)\s*(?:false|0)\b"),
    "ruby": ("VERIFY_NONE", r"\bverify_mode\s*=\s*OpenSSL::SSL::VERIFY_NONE\b"),
    "csharp": ("DangerousAcceptAnyServerCertificateValidator",
               r"\bServerCertificateCustomValidationCallback\s*=\s*(?:HttpClientHandler\.)?DangerousAcceptAnyServerCertificateValidator\b"),
}


def _rule(function, pattern, severity, cwe, title, description, recommendation):
    return {
        "function": function,
        "pattern": pattern,
        "severity": severity,
        "cwe": cwe,
        "title": title,
        "description": description,
        "recommendation": recommendation,
    }


_CMD_TITLE = "Potential command injection"
_CMD_FIX = "Pass a fixed program and an argument list; never build a shell command from input."
_SQL_TITLE = "Potential SQL Injection"
_SQL_FIX = "Use parameterized queries or prepared statements."
_DESER_TITLE = "Unsafe deserialization"
_DESER_FIX = "Do not deserialize untrusted data; use a data-only format such as JSON."
_XSS_TITLE = "Potential cross-site scripting"
_XSS_FIX = "Encode output for its context, or use the framework's auto-escaping."
_EVAL_TITLE = "Dynamic code execution"
_EVAL_FIX = "Avoid evaluating strings as code."
_PATH_TITLE = "Potential path traversal"
_PATH_FIX = "Resolve the path and check it stays inside an allowed directory."


# =========================================================
# RULES (rule engine, one finding per matching line)
# =========================================================

LANGUAGE_RULES: dict[str, list[dict]] = {
    "go": [
        _rule("exec.Command", r"\bexec\.Command(Context)?\s*\(", "HIGH", "CWE-78", _CMD_TITLE,
              "exec.Command runs an operating-system program; arguments from input can change what runs.",
              _CMD_FIX),
        _rule("template.HTML", r"\btemplate\.(HTML|JS|URL|HTMLAttr)\s*\(", "MEDIUM", "CWE-79", _XSS_TITLE,
              "Converting a string to template.HTML/JS/URL disables html/template escaping.", _XSS_FIX),
        _rule("unsafe.Pointer", r"\bunsafe\.Pointer\s*\(", "MEDIUM", "CWE-119",
              "Unsafe pointer conversion",
              "unsafe.Pointer bypasses Go's type and memory safety.",
              "Avoid package unsafe unless strictly required, and review every use."),
    ],
    "rust": [
        _rule("unsafe", r"\bunsafe\s*\{", "MEDIUM", "CWE-119", "Unsafe block",
              "Code in an unsafe block is not checked for memory safety by the compiler.",
              "Minimise unsafe code and document the invariants each block relies on."),
        _rule("mem::transmute", r"\b(mem::)?transmute\s*(::<[^>]*>)?\s*\(", "MEDIUM", "CWE-843",
              "Unchecked type reinterpretation",
              "transmute reinterprets bits as another type with no checks.",
              "Use safe conversions (From/TryFrom, to_ne_bytes) instead."),
        _rule("Command::new shell", r"""\bCommand::new\s*\(\s*"(sh|bash|zsh|cmd|cmd\.exe|powershell)"\s*\)""",
              "HIGH", "CWE-78", _CMD_TITLE,
              "Spawning a shell lets input passed in the command string run arbitrary commands.",
              _CMD_FIX),
    ],
    "csharp": [
        _rule("Process.Start", r"\bProcess\.Start\s*\(", "HIGH", "CWE-78", _CMD_TITLE,
              "Process.Start runs an operating-system program; input can change what runs.", _CMD_FIX),
        _rule("BinaryFormatter",
              r"\bnew\s+(BinaryFormatter|NetDataContractSerializer|LosFormatter|SoapFormatter|ObjectStateFormatter)\s*\(",
              "HIGH", "CWE-502", _DESER_TITLE,
              "This formatter can instantiate arbitrary types from its input.", _DESER_FIX),
        _rule("TypeNameHandling", r"\bTypeNameHandling\s*=\s*TypeNameHandling\.(All|Auto|Objects|Arrays)\b",
              "HIGH", "CWE-502", _DESER_TITLE,
              "Json.NET TypeNameHandling lets the payload choose which type to create.", _DESER_FIX),
        _rule("Html.Raw", r"\bHtml\.Raw\s*\(", "MEDIUM", "CWE-79", _XSS_TITLE,
              "Html.Raw writes a string into the page without encoding.", _XSS_FIX),
        _rule("XmlUrlResolver", r"\bnew\s+XmlUrlResolver\s*\(|\bDtdProcessing\s*=\s*DtdProcessing\.Parse\b",
              "HIGH", "CWE-611", "XML external entity processing",
              "Resolving external entities lets a document read local files or make requests.",
              "Set XmlResolver to null and DtdProcessing to Prohibit."),
    ],
    "php": [
        _rule("eval", r"\beval\s*\(", "CRITICAL", "CWE-95", _EVAL_TITLE,
              "eval() executes a string as PHP code.", _EVAL_FIX),
        _rule("shell function", r"\b(system|exec|shell_exec|passthru|popen|proc_open|pcntl_exec)\s*\(",
              "HIGH", "CWE-78", _CMD_TITLE,
              "This function runs an operating-system command.", _CMD_FIX),
        _rule("backtick", r"`[^`]*\$[^`]*`", "HIGH", "CWE-78", _CMD_TITLE,
              "Backticks run a shell command with the variables interpolated.", _CMD_FIX),
        _rule("unserialize", r"\bunserialize\s*\(", "HIGH", "CWE-502", _DESER_TITLE,
              "unserialize() can instantiate objects and trigger magic methods.", _DESER_FIX),
        _rule("dynamic include", r"\b(include|require)(_once)?\b\s*\(?\s*\$", "HIGH", "CWE-98",
              "File inclusion from a variable",
              "Including a file chosen by a variable can execute attacker-chosen code.",
              "Include only fixed paths, or map input to an allow-list."),
        _rule("echo superglobal", r"\b(echo|print)\b[^;]*\$_(GET|POST|REQUEST|COOKIE)\b", "HIGH", "CWE-79",
              _XSS_TITLE, "Request data is written to the page without encoding.",
              "Wrap output in htmlspecialchars($x, ENT_QUOTES)."),
        # The commonest PHP XSS fix in CrossVul wraps an echoed variable in
        # htmlspecialchars/esc_html; lines already wrapped are dropped by the
        # sanitizer check. $this->... and constants are not request data.
        _rule("echo variable", r"(?:\becho\b|\bprint\b|<\?=)(?=[^;]*\$(?!this\b)[A-Za-z_])", "MEDIUM", "CWE-79",
              _XSS_TITLE, "A variable is written to the page without HTML encoding.",
              "Encode output: htmlspecialchars($x, ENT_QUOTES, 'UTF-8') or your template's escaping."),
    ],
    "ruby": [
        _rule("eval", r"\b(eval|instance_eval|class_eval|module_eval)\b\s*[\(\"'`]?", "CRITICAL", "CWE-95",
              _EVAL_TITLE, "Evaluating a string runs it as Ruby code.", _EVAL_FIX),
        # A shell runs only for a single command string: system("ls", "-l")
        # (an argument list) is not flagged; system("ls #{x}") and
        # system(cmd) are.
        _rule("system", r"\b(system|exec|spawn)\b\s*\(?\s*(\"[^\"]*#\{|[a-z_]\w*\s*\)?\s*$)"
              r"|\bIO\.popen\b|\bOpen3\.\w+|%x[\(\[{]",
              "HIGH", "CWE-78", _CMD_TITLE,
              "This call runs an operating-system command through a shell.", _CMD_FIX),
        _rule("backtick", r"`[^`]*#\{[^`]*`", "HIGH", "CWE-78", _CMD_TITLE,
              "Backticks run a shell command with values interpolated.", _CMD_FIX),
        _rule("Marshal.load", r"\bMarshal\.(load|restore)\s*\(|\bYAML\.(load|unsafe_load)\s*\(",
              "HIGH", "CWE-502", _DESER_TITLE,
              "Marshal.load / YAML.load can instantiate arbitrary objects.",
              "Use JSON, or YAML.safe_load with permitted classes."),
        _rule("html_safe", r"\.html_safe\b|\braw\s*\(", "MEDIUM", "CWE-79", _XSS_TITLE,
              "html_safe / raw() mark a string as already escaped.", _XSS_FIX),
        # ActiveRecord with an interpolated condition string; the fix is the
        # hash or placeholder form: where(name: x) / where("name = ?", x).
        _rule("ActiveRecord interpolation",
              r"\.(where|order|group|having|joins|select|pluck|find_by_sql|exists\?|update_all|delete_all)"
              r"\s*\(\s*\"[^\"]*#\{",
              "HIGH", "CWE-89", _SQL_TITLE,
              "A SQL fragment is built with string interpolation.",
              "Use the hash form where(name: x) or placeholders where(\"name = ?\", x)."),
    ],
    "kotlin": [
        _rule("Runtime.exec", r"\bRuntime(\.getRuntime\(\))?\.exec\s*\(", "HIGH", "CWE-78", _CMD_TITLE,
              "Runtime.exec() runs an operating-system command.", _CMD_FIX),
        _rule("ProcessBuilder", r"\bProcessBuilder\s*\(", "HIGH", "CWE-78", _CMD_TITLE,
              "ProcessBuilder runs an operating-system command.", _CMD_FIX),
        _rule("ObjectInputStream", r"\bObjectInputStream\s*\(", "HIGH", "CWE-502", _DESER_TITLE,
              "ObjectInputStream can instantiate arbitrary classes from its input.", _DESER_FIX),
        _rule("addJavascriptInterface", r"\baddJavascriptInterface\s*\(", "MEDIUM", "CWE-749",
              "Java object exposed to WebView JavaScript",
              "Every public method of the object becomes callable from web content.",
              "Expose only @JavascriptInterface methods, and load only trusted content."),
    ],
    "swift": [
        _rule("Process", r"\bProcess\s*\(\s*\)|\bNSTask\s*\(\s*\)|\bsystem\s*\(", "HIGH", "CWE-78",
              _CMD_TITLE, "This runs an operating-system program.", _CMD_FIX),
        _rule("NSKeyedUnarchiver", r"\bNSKeyedUnarchiver\.unarchiveObject\s*\(|\bNSUnarchiver\b",
              "HIGH", "CWE-502", _DESER_TITLE,
              "Non-secure unarchiving can instantiate any class named in the archive.",
              "Use unarchivedObject(ofClass:from:) with secure coding."),
        _rule("evaluateJavaScript", r"\bevaluateJavaScript\s*\(\s*\"[^\"]*\\\(", "MEDIUM", "CWE-95",
              _EVAL_TITLE, "JavaScript built with string interpolation runs in the web view.", _EVAL_FIX),
    ],
}


# =========================================================
# EXTRA WEAK-CRYPTO PATTERNS (added to detect_weak_cryptography)
# =========================================================

WEAK_CRYPTO_PATTERNS = [
    ("md5", r"\bmd5\.(New|Sum)\s*\(|\bMd5::new\b|\bmd5::compute\b|\bMD5\.Create\s*\(|"
            r"\bMD5CryptoServiceProvider\b|\bDigest::MD5\b|\bInsecure\.MD5\b|\bCC_MD5\s*\(", "MD5"),
    ("sha1", r"\bsha1\.(New|Sum)\s*\(|\bSha1::new\b|\bSHA1\.Create\s*\(|\bSHA1Managed\b|"
             r"\bSHA1CryptoServiceProvider\b|\bDigest::SHA1\b|\bInsecure\.SHA1\b|\bCC_SHA1\s*\(", "SHA-1"),
    ("des", r"\b(des|rc4)\.NewCipher\s*\(|\b(DES|TripleDES|RC2)\.Create\s*\(|"
            r"\bDESCryptoServiceProvider\b|OpenSSL::Cipher\.new\s*\(\s*['\"](des|rc4)", "DES/RC4"),
]


# =========================================================
# SQL: how a query is built dynamically, per language
# =========================================================

DYNAMIC_SQL = {
    "go": r"\+|\bSprintf\s*\(",
    "rust": r"\+|\bformat!\s*\(",
    "csharp": r"\+|\$@?\"|@\$\"|\b[Ss]tring\.Format\s*\(",
    "php": r"\"[^\"]*\$\w|\.\s*\$\w|\$\w+\s*\.",
    "ruby": r"#\{|\+",
    "kotlin": r"\+|\"[^\"]*\$\{?\w",
    "swift": r"\+|\\\(",
}


# =========================================================
# TAINT PROFILES
# =========================================================
#
#   sources:     (regex, group) pairs; the group is the variable that
#                becomes tainted on that line
#   seeds:       names tainted from the first line (superglobals, argv)
#   sinks:       name -> details; `query_index` is which argument is the
#                query for SQL sinks whose first argument is a connection
#   assignment:  regex with groups (target, expression)


def _sink(cwe, severity, title, description, recommendation, query_index=0):
    return {
        "cwe": cwe, "severity": severity, "title": title,
        "description": description, "recommendation": recommendation,
        "query_index": query_index,
    }


def _cmd_sink(name):
    return _sink("CWE-78", "CRITICAL", _CMD_TITLE, f"Tainted input reaches {name}.", _CMD_FIX)


def _sql_sink(name, query_index=0):
    return _sink("CWE-89", "CRITICAL", _SQL_TITLE, f"Tainted input reaches {name}.", _SQL_FIX, query_index)


def _sink_of(cwe, title, fix):
    return lambda name: _sink(cwe, "HIGH", title, f"Tainted input reaches {name}.", fix)


_xss = _sink_of("CWE-79", _XSS_TITLE, _XSS_FIX)
_path = _sink_of("CWE-22", _PATH_TITLE, _PATH_FIX)
_deser = _sink_of("CWE-502", _DESER_TITLE, _DESER_FIX)
_eval = _sink_of("CWE-95", _EVAL_TITLE, _EVAL_FIX)

_LET = r"\b(?:let|var|val)\s+(?:mut\s+)?([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*"

TAINT_PROFILES: dict[str, dict] = {
    "go": {
        "sources": [
            (r"\b([A-Za-z_]\w*)\s*(?:,\s*\w+\s*)?:?=\s*(?:r|req)\.(?:URL\.Query\(\)\.Get|FormValue|"
             r"PostFormValue|Header\.Get)\s*\(", 1),
            (r"\b([A-Za-z_]\w*)\s*(?:,\s*\w+\s*)?:?=\s*(?:os\.Getenv|c\.(?:Query|Param|PostForm|GetHeader|"
             r"DefaultQuery))\s*\(", 1),
            (r"\b([A-Za-z_]\w*)\s*(?:,\s*\w+\s*)?:?=\s*os\.Args\b", 1),
            (r"\b([A-Za-z_]\w*)\s*(?:,\s*\w+\s*)?:?=\s*\w+\.ReadString\s*\(", 1),
        ],
        "seeds": set(),
        "sinks": {
            "exec.Command": _cmd_sink("exec.Command"),
            "exec.CommandContext": _cmd_sink("exec.CommandContext"),
            "Query": _sql_sink("Query()"),
            "QueryRow": _sql_sink("QueryRow()"),
            "Exec": _sql_sink("Exec()"),
            "template.HTML": _xss("template.HTML"),
            "os.Open": _path("os.Open"),
            "os.ReadFile": _path("os.ReadFile"),
            "ioutil.ReadFile": _path("ioutil.ReadFile"),
        },
        "assignment": r"\b([A-Za-z_]\w*)\s*(?:,\s*\w+\s*)?:?=(?!=)\s*(.+)",
    },
    "rust": {
        "sources": [
            (_LET + r"(?:std::)?env::(?:var|args)\b", 1),
            (r"\bread_line\s*\(\s*&mut\s+([A-Za-z_]\w*)", 1),
            (_LET + r"(?:req|request)\.(?:query|param|body)\b", 1),
        ],
        "seeds": set(),
        "sinks": {
            "Command::new": _cmd_sink("Command::new"),
            "arg": _cmd_sink("Command::arg"),
            "args": _cmd_sink("Command::args"),
            "query": _sql_sink("query()"),
            "execute": _sql_sink("execute()"),
            "File::open": _path("File::open"),
            "fs::read_to_string": _path("fs::read_to_string"),
        },
        "assignment": r"(?:\blet\s+(?:mut\s+)?)?\b([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*(.+)",
    },
    "csharp": {
        "sources": [
            (r"\b(?:var|string|object|String)\s+([A-Za-z_]\w*)\s*=\s*(?:Request\.(?:Query|Form|QueryString|"
             r"Params|Headers|Cookies)\b|Request\s*\[|Console\.ReadLine\s*\(|"
             r"Environment\.GetEnvironmentVariable\s*\()", 1),
        ],
        "seeds": set(),
        "args_param": r"\bstring\s*\[\]\s+args\b",
        "sinks": {
            "Process.Start": _cmd_sink("Process.Start"),
            "SqlCommand": _sql_sink("SqlCommand"),
            "ExecuteSqlRaw": _sql_sink("ExecuteSqlRaw"),
            "FromSqlRaw": _sql_sink("FromSqlRaw"),
            "ExecuteSqlCommand": _sql_sink("ExecuteSqlCommand"),
            "Response.Write": _xss("Response.Write"),
            "Html.Raw": _xss("Html.Raw"),
            "File.ReadAllText": _path("File.ReadAllText"),
            "File.OpenRead": _path("File.OpenRead"),
        },
        "assignment": r"\b([A-Za-z_]\w*)\s*=(?!=)\s*(.+)",
    },
    "php": {
        "sources": [
            (r"\$([A-Za-z_]\w*)\s*=\s*\$_(?:GET|POST|REQUEST|COOKIE|SERVER|FILES)\b", 1),
            (r"\$([A-Za-z_]\w*)\s*=\s*(?:file_get_contents\s*\(\s*['\"]php://input|getenv\s*\(|\$argv\b)", 1),
        ],
        # Superglobals are tainted wherever they appear.
        "seeds": {"_GET", "_POST", "_REQUEST", "_COOKIE", "argv"},
        "sinks": {
            "system": _cmd_sink("system()"),
            "exec": _cmd_sink("exec()"),
            "shell_exec": _cmd_sink("shell_exec()"),
            "passthru": _cmd_sink("passthru()"),
            "popen": _cmd_sink("popen()"),
            "proc_open": _cmd_sink("proc_open()"),
            "eval": _eval("eval()"),
            "mysqli_query": _sql_sink("mysqli_query()", query_index=1),
            "mysql_query": _sql_sink("mysql_query()"),
            "pg_query": _sql_sink("pg_query()", query_index=1),
            "query": _sql_sink("query()"),
            "unserialize": _deser("unserialize()"),
            "file_get_contents": _path("file_get_contents()"),
            "fopen": _path("fopen()"),
            "include": _path("include"),
            "require": _path("require"),
        },
        "assignment": r"\$([A-Za-z_]\w*)\s*\.?=(?!=)\s*(.+)",
    },
    "ruby": {
        "sources": [
            (r"\b([a-z_]\w*)\s*=\s*(?:params|cookies|ENV)\s*\[", 1),
            (r"\b([a-z_]\w*)\s*=\s*request\.(?:params|query_string|body|headers)\b", 1),
            (r"\b([a-z_]\w*)\s*=\s*(?:\$stdin\.|STDIN\.)?gets\b", 1),
            (r"\b([a-z_]\w*)\s*=\s*ARGV\b", 1),
        ],
        "seeds": {"params", "ARGV"},
        # Ruby calls often omit parentheses: `system "ls #{x}"`.
        "bare_calls": True,
        "sinks": {
            "system": _cmd_sink("system"),
            "exec": _cmd_sink("exec"),
            "spawn": _cmd_sink("spawn"),
            "IO.popen": _cmd_sink("IO.popen"),
            "eval": _eval("eval"),
            "instance_eval": _eval("instance_eval"),
            "find_by_sql": _sql_sink("find_by_sql"),
            "execute": _sql_sink("execute"),
            "exec_query": _sql_sink("exec_query"),
            "Marshal.load": _deser("Marshal.load"),
            "YAML.load": _deser("YAML.load"),
            "File.read": _path("File.read"),
            "File.open": _path("File.open"),
            "send_file": _path("send_file"),
        },
        "assignment": r"\b([a-z_]\w*)\s*=(?!=)\s*(.+)",
    },
    "kotlin": {
        "sources": [
            (r"\b(?:val|var)\s+([A-Za-z_]\w*)\s*(?::\s*[\w?<>]+)?\s*=\s*(?:request\.getParameter|"
             r"request\.getHeader|readLine|readln|System\.getenv|intent\.get\w*Extra|"
             r"call\.(?:parameters|receive\w*|request\.queryParameters))\b", 1),
        ],
        "seeds": set(),
        "args_param": r"\bargs\s*:\s*Array\s*<\s*String\s*>",
        "sinks": {
            "Runtime.getRuntime().exec": _cmd_sink("Runtime.exec()"),
            "ProcessBuilder": _cmd_sink("ProcessBuilder"),
            "rawQuery": _sql_sink("rawQuery()"),
            "execSQL": _sql_sink("execSQL()"),
            "executeQuery": _sql_sink("executeQuery()"),
            "executeUpdate": _sql_sink("executeUpdate()"),
            "execute": _sql_sink("execute()"),
            "loadUrl": _xss("WebView.loadUrl()"),
            "File": _path("File()"),
        },
        "assignment": r"\b(?:val|var)?\s*([A-Za-z_]\w*)\s*(?::\s*[\w?<>]+)?\s*=(?!=)\s*(.+)",
    },
    "swift": {
        "sources": [
            (r"\b(?:let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=\s*(?:readLine\s*\(|CommandLine\.arguments|"
             r"ProcessInfo\.processInfo\.environment|req(?:uest)?\.(?:query|parameters|content))", 1),
        ],
        "seeds": set(),
        "sinks": {
            "sqlite3_exec": _sql_sink("sqlite3_exec()", query_index=1),
            "sqlite3_prepare_v2": _sql_sink("sqlite3_prepare_v2()", query_index=1),
            "system": _cmd_sink("system()"),
            "evaluateJavaScript": _eval("evaluateJavaScript()"),
            "loadHTMLString": _xss("loadHTMLString()"),
            "FileManager.default.contents": _path("FileManager.contents()"),
        },
        "assignment": r"\b(?:let|var)?\s*([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*(.+)",
    },
}

# String interpolation syntax per language, used when masking literals.
#   "#{"  Ruby       "$"  PHP / Kotlin (identifier or {expr})
#   "\\(" Swift      "$\"" C# interpolated string prefix
INTERPOLATION = {
    "ruby": "ruby",
    "php": "dollar",
    "kotlin": "dollar",
    "swift": "swift",
    "csharp": "csharp",
}


# =========================================================
# FRAMEWORK SOURCES AND XSS SINKS (Phase 2, from CrossVul fix patterns)
# =========================================================
#
# Added to the taint engine's per-language lists. A sink whose name ends in
# " =" is a property assignment (`el.innerHTML = x`): the value is the rest
# of the line. `bare_sinks` are statements without parentheses (PHP `echo`).

_DECL = r"(?:\b(?:const|let|var)\s+)?([A-Za-z_$][\w$]*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*"

EXTRA_TAINT_SOURCES: dict[str, list[tuple[str, int]]] = {
    "python": [
        (r"\b([A-Za-z_]\w*)\s*=\s*request\.(?:GET|POST|values|cookies|headers|data|files|get_json|args|form)\b", 1),
        (r"\b([A-Za-z_]\w*)\s*=\s*self\.(?:get_argument|get_query_argument|get_body_argument)\s*\(", 1),
        (r"\b([A-Za-z_]\w*)\s*=\s*self\.request\.(?:arguments|body|query)\b", 1),
        (r"\b([A-Za-z_]\w*)\s*=\s*sys\.argv\b", 1),
    ],
    "javascript": [
        (_DECL + r"(?:req|request)\.(?:query|body|params|cookies|headers)\b", 1),
        (_DECL + r"(?:window\.)?location\.(?:hash|search|href)\b", 1),
        (_DECL + r"document\.(?:URL|documentURI|referrer|cookie|location)\b", 1),
        (_DECL + r"\$\([^)]*\)\.val\s*\(\s*\)", 1),
        (_DECL + r"(?:localStorage|sessionStorage)\.getItem\s*\(", 1),
        (_DECL + r"(?:event|e|evt|message)\.data\b", 1),
        (_DECL + r"new\s+URLSearchParams\s*\(", 1),
    ],
    "java": [
        (r"\b(?:String|Object|var)\s+([A-Za-z_]\w*)\s*=\s*\w+\.get(?:Parameter|Header|QueryString|"
         r"PathInfo|RequestURI)\s*\(", 1),
        (r"@(?:RequestParam|PathVariable|RequestHeader|RequestBody|CookieValue)\b[^,)]*?\s([A-Za-z_]\w*)\s*[,)]", 1),
    ],
}

EXTRA_PROFILE_SOURCES: dict[str, list[tuple[str, int]]] = {
    "php": [
        (r"\$([A-Za-z_]\w*)\s*=\s*\$(?:request|req|this->request)->(?:input|get|query|post|param|"
         r"getParam|getQuery|getPost)\s*\(", 1),
        (r"\$([A-Za-z_]\w*)\s*=\s*\$this->input->(?:get|post|get_post|cookie)\s*\(", 1),
        (r"\$([A-Za-z_]\w*)\s*=\s*(?:GETPOST|Request::(?:get|input|query))\s*\(", 1),
    ],
}


def _xss_sink(name):
    return {
        "cwe": "CWE-79", "severity": "HIGH", "title": _XSS_TITLE,
        "description": f"Tainted input reaches {name} without HTML encoding.",
        "recommendation": _XSS_FIX, "query_index": 0,
    }


EXTRA_TAINT_SINKS: dict[str, dict[str, dict]] = {
    "python": {name: _xss_sink(name) for name in
               ("render_template_string", "Markup", "mark_safe", "HttpResponse", "make_response")},
    "javascript": {
        **{name: _xss_sink(name) for name in
           ("innerHTML =", "outerHTML =", "document.write", "document.writeln", "insertAdjacentHTML",
            "res.send", "res.write", "html")},
    },
    "java": {name: _xss_sink(name) for name in
             ("getWriter().print", "getWriter().println", "getWriter().write")},
    "go": {name: _xss_sink(name) for name in ("fmt.Fprintf", "fmt.Fprint", "w.Write", "io.WriteString")},
    "php": {name: _xss_sink(name) for name in ("echo", "print", "printf")},
    "ruby": {name: _xss_sink(name) for name in ("raw",)},
}

# PHP `echo $x;` has no parentheses.
BARE_SINKS = {"php": {"echo", "print"}}

# Merge the profile-based languages here; taint_service merges the rest.
for _language, _sources in EXTRA_PROFILE_SOURCES.items():
    TAINT_PROFILES[_language]["sources"] = TAINT_PROFILES[_language]["sources"] + _sources
for _language in ("go", "php", "ruby"):
    TAINT_PROFILES[_language]["sinks"] = {**TAINT_PROFILES[_language]["sinks"], **EXTRA_TAINT_SINKS[_language]}
