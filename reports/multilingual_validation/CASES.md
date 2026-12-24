# Per-case results

[Summary and assumptions](README.md) - [Exact source and outputs](results.json)

CWE IDs are followed by the 1-based line. Repeated entries show multiple scanner findings. The ML column shows the binary outcome and score rounded to six decimals. Unsupported means outside C/C++ coverage. Unscored means an eligible snippet had no usable graph.

| ID | Group | Language | Case | Expected | Static findings | Static outcome | ML outcome |
|---:|---|---|---|---|---|---|---|
| 1 | regression | c | strcpy | CWE-120@3 | CWE-120@3 | TP | FN 0.314051 |
| 2 | regression | c | gets | CWE-242@3 | CWE-242@3 | TP | FN 0.225417 |
| 3 | regression | c | format string | CWE-134@2 | CWE-134@2 | TP | FN 0.204342 |
| 4 | regression | c | command injection | CWE-78@3 | CWE-78@3 | TP | FN 0.259826 |
| 5 | regression | c | hardcoded secret | CWE-798@1 | CWE-798@1 | TP | unscored |
| 6 | regression | c | weak hash | CWE-327@2 | CWE-327@2 | TP | FN 0.163445 |
| 7 | regression | cpp | sprintf | CWE-120@3 | CWE-120@3 | TP | FN 0.275130 |
| 8 | regression | cpp | strcat | CWE-120@3 | CWE-120@3 | TP | FN 0.297470 |
| 9 | regression | cpp | system | CWE-78@3 | CWE-78@3 | TP | FN 0.224055 |
| 10 | regression | python | eval | CWE-95@2 | CWE-95@2, CWE-95@2 | TP | unsupported |
| 11 | regression | python | os.system | CWE-78@3 | CWE-78@3, CWE-78@3 | TP | unsupported |
| 12 | regression | python | subprocess shell | CWE-78@3 | CWE-78@3, CWE-78@3 | TP | unsupported |
| 13 | regression | python | sql concat | CWE-89@2 | CWE-89@2, CWE-89@2 | TP | unsupported |
| 14 | regression | python | sql f-string | CWE-89@3 | CWE-89@2, CWE-89@3 | TP | unsupported |
| 15 | regression | python | sql % operator | CWE-89@2 | CWE-89@2, CWE-89@2 | TP | unsupported |
| 16 | regression | python | pickle | CWE-502@3 | CWE-502@3 | TP | unsupported |
| 17 | regression | python | yaml.load | CWE-502@2 | CWE-502@2 | TP | unsupported |
| 18 | regression | python | hardcoded key | CWE-798@1 | CWE-798@1 | TP | unsupported |
| 19 | regression | python | md5 | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 20 | regression | python | hashlib.new sha1 | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 21 | regression | javascript | eval | CWE-95@2 | CWE-95@2, CWE-95@2 | TP | unsupported |
| 22 | regression | javascript | innerHTML | CWE-79@2 | CWE-79@2, CWE-79@2 | TP | unsupported |
| 23 | regression | javascript | innerHTML template | CWE-79@1 | CWE-79@1 | TP | unsupported |
| 24 | regression | javascript | document.write | CWE-79@1 | CWE-79@1 | TP | unsupported |
| 25 | regression | javascript | child_process | CWE-78@2 | CWE-78@2 | TP | unsupported |
| 26 | regression | javascript | sql concat | CWE-89@1 | CWE-89@1 | TP | unsupported |
| 27 | regression | javascript | md5 | CWE-327@1 | CWE-327@1 | TP | unsupported |
| 28 | regression | javascript | hardcoded secret | CWE-798@1 | CWE-798@1 | TP | unsupported |
| 29 | regression | java | Runtime.exec | CWE-78@4 | CWE-78@4, CWE-78@4 | TP | unsupported |
| 30 | regression | java | sql concat | CWE-89@3 | CWE-89@3 | TP | unsupported |
| 31 | regression | java | deserialization | CWE-502@3 | CWE-502@3 | TP | unsupported |
| 32 | regression | java | MessageDigest MD5 | CWE-327@3 | CWE-327@3 | TP | unsupported |
| 33 | regression | java | DES cipher | CWE-327@3 | CWE-327@3 | TP | unsupported |
| 34 | regression | java | hardcoded secret | CWE-798@2 | CWE-798@2 | TP | unsupported |
| 35 | regression | typescript | eval | CWE-95@2 | CWE-95@2, CWE-95@2 | TP | unsupported |
| 36 | regression | typescript | innerHTML | CWE-79@2 | CWE-79@2, CWE-79@2 | TP | unsupported |
| 37 | regression | typescript | sql template | CWE-89@2 | CWE-89@2, CWE-89@2 | TP | unsupported |
| 38 | regression | typescript | child_process | CWE-78@2 | CWE-78@2 | TP | unsupported |
| 39 | regression | go | exec.Command taint | CWE-78@4 | CWE-78@4, CWE-78@4 | TP | unsupported |
| 40 | regression | go | sql Sprintf | CWE-89@3 | CWE-89@3 | TP | unsupported |
| 41 | regression | go | sql concat taint | CWE-89@5 | CWE-89@4, CWE-89@5 | TP | unsupported |
| 42 | regression | go | template.HTML | CWE-79@3 | CWE-79@3 | TP | unsupported |
| 43 | regression | go | printf variable format | CWE-134@3 | CWE-134@3 | TP | unsupported |
| 44 | regression | go | TLS verify off | CWE-295@2 | CWE-295@2 | TP | unsupported |
| 45 | regression | go | md5 | CWE-327@3 | CWE-327@3 | TP | unsupported |
| 46 | regression | go | hardcoded secret | CWE-798@3 | CWE-798@3 | TP | unsupported |
| 47 | regression | rust | command taint | CWE-78@3 | CWE-78@3 | TP | unsupported |
| 48 | regression | rust | shell command | CWE-78@2 | CWE-78@2 | TP | unsupported |
| 49 | regression | rust | sql format! | CWE-89@2 | CWE-89@2 | TP | unsupported |
| 50 | regression | rust | unsafe block | CWE-119@2 | CWE-119@2 | TP | unsupported |
| 51 | regression | rust | transmute | CWE-843@2 | CWE-119@2, CWE-843@2 | TP | unsupported |
| 52 | regression | rust | md5 | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 53 | regression | csharp | Process.Start taint | CWE-78@4 | CWE-78@4, CWE-78@4 | TP | unsupported |
| 54 | regression | csharp | sql concat | CWE-89@3 | CWE-89@3 | TP | unsupported |
| 55 | regression | csharp | sql interpolation | CWE-89@3 | CWE-89@3 | TP | unsupported |
| 56 | regression | csharp | BinaryFormatter | CWE-502@3 | CWE-502@3 | TP | unsupported |
| 57 | regression | csharp | Html.Raw | CWE-79@3 | CWE-79@3 | TP | unsupported |
| 58 | regression | csharp | MD5 | CWE-327@3 | CWE-327@3 | TP | unsupported |
| 59 | regression | csharp | hardcoded secret | CWE-798@2 | CWE-798@2 | TP | unsupported |
| 60 | regression | php | system superglobal | CWE-78@2 | CWE-78@2, CWE-78@2 | TP | unsupported |
| 61 | regression | php | shell_exec taint | CWE-78@3 | CWE-78@3, CWE-78@3 | TP | unsupported |
| 62 | regression | php | sql interpolation | CWE-89@3 | CWE-89@3, CWE-89@3 | TP | unsupported |
| 63 | regression | php | sql concat | CWE-89@2 | CWE-89@2 | TP | unsupported |
| 64 | regression | php | eval | CWE-95@2 | CWE-95@2 | TP | unsupported |
| 65 | regression | php | unserialize | CWE-502@2 | CWE-502@2, CWE-502@2 | TP | unsupported |
| 66 | regression | php | dynamic include | CWE-98@2 | CWE-98@2 | TP | unsupported |
| 67 | regression | php | echo superglobal | CWE-79@2 | CWE-79@2, CWE-79@2, CWE-79@2 | TP | unsupported |
| 68 | regression | php | md5 password | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 69 | regression | ruby | system interpolation | CWE-78@2 | CWE-78@2, CWE-78@2 | TP | unsupported |
| 70 | regression | ruby | system without parens | CWE-78@2 | CWE-78@2, CWE-78@2 | TP | unsupported |
| 71 | regression | ruby | backticks | CWE-78@2 | CWE-78@2 | TP | unsupported |
| 72 | regression | ruby | sql interpolation | CWE-89@2 | CWE-89@2, CWE-89@2, CWE-89@2 | TP | unsupported |
| 73 | regression | ruby | eval | CWE-95@2 | CWE-95@2, CWE-95@2 | TP | unsupported |
| 74 | regression | ruby | Marshal.load | CWE-502@1 | CWE-502@1 | TP | unsupported |
| 75 | regression | ruby | html_safe | CWE-79@2 | CWE-79@2 | TP | unsupported |
| 76 | regression | ruby | md5 | CWE-327@1 | CWE-327@1 | TP | unsupported |
| 77 | regression | kotlin | Runtime.exec taint | CWE-78@3 | CWE-78@3, CWE-78@3 | TP | unsupported |
| 78 | regression | kotlin | sql template | CWE-89@2 | CWE-89@2 | TP | unsupported |
| 79 | regression | kotlin | ObjectInputStream | CWE-502@2 | CWE-502@2 | TP | unsupported |
| 80 | regression | kotlin | MD5 | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 81 | regression | kotlin | hardcoded secret | CWE-798@1 | CWE-798@1 | TP | unsupported |
| 82 | regression | php | echo variable | CWE-79@3 | CWE-79@3 | TP | unsupported |
| 83 | regression | php | short echo tag | CWE-79@1 | CWE-79@1 | TP | unsupported |
| 84 | regression | ruby | ActiveRecord interpolation | CWE-89@1 | CWE-89@1 | TP | unsupported |
| 85 | regression | javascript | jQuery html | CWE-79@1 | CWE-79@1 | TP | unsupported |
| 86 | regression | python | mark_safe on a value | CWE-79@2 | CWE-79@2 | TP | unsupported |
| 87 | regression | swift | sqlite interpolation | CWE-89@2 | CWE-89@2 | TP | unsupported |
| 88 | regression | swift | sqlite taint | CWE-89@4 | CWE-89@3, CWE-89@4 | TP | unsupported |
| 89 | regression | swift | Process | CWE-78@2 | CWE-78@2 | TP | unsupported |
| 90 | regression | swift | NSKeyedUnarchiver | CWE-502@2 | CWE-502@2 | TP | unsupported |
| 91 | regression | swift | Insecure.MD5 | CWE-327@2 | CWE-327@2 | TP | unsupported |
| 92 | regression | swift | hardcoded secret | CWE-798@1 | CWE-798@1 | TP | unsupported |
| 93 | regression | c | pure arithmetic | Benign | None | TN | TN 0.264358 |
| 94 | regression | c | printf literal format | Benign | None | TN | TN 0.268941 |
| 95 | regression | c | bounded copy | Benign | None | TN | TN 0.451810 |
| 96 | regression | cpp | pure arithmetic | Benign | None | TN | TN 0.264358 |
| 97 | regression | python | pure function | Benign | None | TN | unsupported |
| 98 | regression | python | parameterized sql %s | Benign | None | TN | unsupported |
| 99 | regression | python | parameterized sql ? | Benign | None | TN | unsupported |
| 100 | regression | python | yaml.safe_load | Benign | None | TN | unsupported |
| 101 | regression | python | yaml.load SafeLoader | Benign | None | TN | unsupported |
| 102 | regression | python | subprocess list | Benign | None | TN | unsupported |
| 103 | regression | python | sha256 | Benign | None | TN | unsupported |
| 104 | regression | javascript | pure function | Benign | None | TN | unsupported |
| 105 | regression | javascript | textContent | Benign | None | TN | unsupported |
| 106 | regression | javascript | constant innerHTML | Benign | None | TN | unsupported |
| 107 | regression | javascript | innerHTML comparison | Benign | None | TN | unsupported |
| 108 | regression | javascript | sha256 | Benign | None | TN | unsupported |
| 109 | regression | java | pure method | Benign | None | TN | unsupported |
| 110 | regression | java | prepared statement | Benign | None | TN | unsupported |
| 111 | regression | java | SHA-256 | Benign | None | TN | unsupported |
| 112 | regression | python | dict.update with + | Benign | None | TN | unsupported |
| 113 | regression | python | method named eval | Benign | None | TN | unsupported |
| 114 | regression | python | variable named *_from | Benign | None | TN | unsupported |
| 115 | regression | javascript | Selected in a template | Benign | None | TN | unsupported |
| 116 | regression | go | English 'from' in a string | Benign | None | TN | unsupported |
| 117 | regression | php | echo esc_html | Benign | None | TN | unsupported |
| 118 | regression | php | short echo htmlspecialchars | Benign | None | TN | unsupported |
| 119 | regression | php | echo $this member | Benign | None | TN | unsupported |
| 120 | regression | php | intval in a query | Benign | None | TN | unsupported |
| 121 | regression | php | int cast in a query | Benign | None | TN | unsupported |
| 122 | regression | php | escapeshellarg | Benign | None | TN | unsupported |
| 123 | regression | ruby | ActiveRecord hash condition | Benign | None | TN | unsupported |
| 124 | regression | ruby | ActiveRecord placeholder | Benign | None | TN | unsupported |
| 125 | regression | javascript | jQuery text | Benign | None | TN | unsupported |
| 126 | regression | javascript | jQuery html literal | Benign | None | TN | unsupported |
| 127 | regression | javascript | jQuery html escaped | Benign | None | TN | unsupported |
| 128 | regression | python | mark_safe on a literal | Benign | None | TN | unsupported |
| 129 | regression | python | shlex.quote | Benign | None | TN | unsupported |
| 130 | regression | typescript | pure function | Benign | None | TN | unsupported |
| 131 | regression | typescript | type assertion | Benign | None | TN | unsupported |
| 132 | regression | typescript | textContent | Benign | None | TN | unsupported |
| 133 | regression | go | pure function | Benign | None | TN | unsupported |
| 134 | regression | go | parameterized sql | Benign | None | TN | unsupported |
| 135 | regression | go | printf constant format | Benign | None | TN | unsupported |
| 136 | regression | go | sha256 | Benign | None | TN | unsupported |
| 137 | regression | rust | pure function | Benign | None | TN | unsupported |
| 138 | regression | rust | fixed command | Benign | None | TN | unsupported |
| 139 | regression | rust | bound sql | Benign | None | TN | unsupported |
| 140 | regression | csharp | pure method | Benign | None | TN | unsupported |
| 141 | regression | csharp | parameterized sql | Benign | None | TN | unsupported |
| 142 | regression | csharp | SHA256 | Benign | None | TN | unsupported |
| 143 | regression | php | pure function | Benign | None | TN | unsupported |
| 144 | regression | php | prepared statement | Benign | None | TN | unsupported |
| 145 | regression | php | escaped output | Benign | None | TN | unsupported |
| 146 | regression | ruby | pure method | Benign | None | TN | unsupported |
| 147 | regression | ruby | parameterized where | Benign | None | TN | unsupported |
| 148 | regression | ruby | system argument list | Benign | None | TN | unsupported |
| 149 | regression | ruby | safe yaml | Benign | None | TN | unsupported |
| 150 | regression | kotlin | pure function | Benign | None | TN | unsupported |
| 151 | regression | kotlin | bound sql | Benign | None | TN | unsupported |
| 152 | regression | kotlin | SHA-256 | Benign | None | TN | unsupported |
| 153 | regression | swift | pure function | Benign | None | TN | unsupported |
| 154 | regression | swift | bound sqlite | Benign | None | TN | unsupported |
| 155 | regression | swift | SHA256 | Benign | None | TN | unsupported |
| 156 | paired | c | fixed credential | CWE-798@2 | None | FN | FN 0.252384 |
| 157 | paired | c | caller credential | Benign | None | TN | TN 0.296654 |
| 158 | paired | cpp | fixed credential | CWE-798@2 | None | FN | FN 0.252384 |
| 159 | paired | cpp | caller credential | Benign | None | TN | TN 0.296654 |
| 160 | paired | python | fixed credential | CWE-798@2 | None | FN | unsupported |
| 161 | paired | python | caller credential | Benign | None | TN | unsupported |
| 162 | paired | javascript | fixed credential | CWE-798@2 | None | FN | unsupported |
| 163 | paired | javascript | caller credential | Benign | None | TN | unsupported |
| 164 | paired | typescript | fixed credential | CWE-798@2 | None | FN | unsupported |
| 165 | paired | typescript | caller credential | Benign | None | TN | unsupported |
| 166 | paired | java | fixed credential | CWE-798@2 | None | FN | unsupported |
| 167 | paired | java | caller credential | Benign | None | TN | unsupported |
| 168 | paired | go | fixed credential | CWE-798@3 | None | FN | unsupported |
| 169 | paired | go | caller credential | Benign | None | TN | unsupported |
| 170 | paired | rust | fixed credential | CWE-798@2 | None | FN | unsupported |
| 171 | paired | rust | caller credential | Benign | None | TN | unsupported |
| 172 | paired | csharp | fixed credential | CWE-798@2 | None | FN | unsupported |
| 173 | paired | csharp | caller credential | Benign | None | TN | unsupported |
| 174 | paired | ruby | fixed credential | CWE-798@2 | None | FN | unsupported |
| 175 | paired | ruby | caller credential | Benign | None | TN | unsupported |
| 176 | paired | php | fixed credential | CWE-798@2 | None | FN | unsupported |
| 177 | paired | php | caller credential | Benign | None | TN | unsupported |
| 178 | paired | swift | fixed credential | CWE-798@2 | None | FN | unsupported |
| 179 | paired | swift | caller credential | Benign | None | TN | unsupported |
| 180 | paired | kotlin | fixed credential | CWE-798@2 | None | FN | unsupported |
| 181 | paired | kotlin | caller credential | Benign | None | TN | unsupported |
| 182 | paired | c | array read | CWE-125@3 | None | FN | FN 0.193147 |
| 183 | paired | c | array read | Benign | None | TN | TN 0.256832 |
| 184 | paired | c | array write | CWE-787@3 | None | FN | FN 0.176672 |
| 185 | paired | c | array write | Benign | None | TN | TN 0.258326 |
| 186 | paired | c | pointer lifetime | CWE-416@3 | None | FN | FN 0.340705 |
| 187 | paired | c | pointer lifetime | Benign | None | TN | TN 0.346873 |
| 188 | paired | c | message format | CWE-134@3 | None | FN | FN 0.256832 |
| 189 | paired | c | message format | Benign | None | TN | TN 0.250913 |
| 190 | paired | cpp | array read | CWE-125@3 | None | FN | FN 0.193147 |
| 191 | paired | cpp | array read | Benign | None | TN | TN 0.256832 |
| 192 | paired | cpp | array write | CWE-787@3 | None | FN | FN 0.176672 |
| 193 | paired | cpp | array write | Benign | None | TN | TN 0.258326 |
| 194 | paired | cpp | pointer lifetime | CWE-416@3 | None | FN | FN 0.340705 |
| 195 | paired | cpp | pointer lifetime | Benign | None | TN | TN 0.346873 |
| 196 | paired | cpp | message format | CWE-134@3 | None | FN | FN 0.256832 |
| 197 | paired | cpp | message format | Benign | None | TN | TN 0.250913 |
