"""Synthetic source fixtures. No snippets are executed."""
import pytest

from app.services.cfg_service import build_cfg
from app.services.cpg_service import build_cpg
from app.services.dfg_service import build_dfg
from app.services.ml_service import extract_functions
from app.services.parser_service import get_parser
from app.services.vulnerability_service import detect_rule_based_vulnerabilities
from backend.ml.graphs.extraction import ExtractedFunction, extract_function


def parse(lang, code):
    root = get_parser(lang, code).parse(code.encode()).root_node
    assert not root.has_error
    return root


def links(lang, code):
    root = parse(lang, code)
    graph = build_cpg(root, language=lang)
    assert graph == build_cpg(root, language=lang)
    assert graph["metadata"]["ast_dfg_edges"]
    dfg = build_dfg(root, language=lang)
    nodes = dfg["nodes"]
    return {(nodes[e["source"]]["variable"], nodes[e["source"]]["start_line"],
             nodes[e["target"]]["start_line"]) for e in dfg["edges"]}


@pytest.mark.parametrize("lang,code", [
    ("python", "def f(b):\n x=0\n if b:\n  x=1\n return x"),
    ("java", "class C { int f(boolean b){\n int x=0;\n if(b)\n x=1;\n return x; }}"),
    ("javascript", "function f(b){\n let x=0;\n if(b)\n x=1;\n return x;}"),
    ("typescript", "function f(b:boolean){\n let x=0;\n if(b)\n x=1;\n return x;}"),
])
def test_reaching_branches_and_backedges(lang, code):
    assert {("x", 2, 5), ("x", 4, 5)} <= links(lang, code)
    loop = code.replace("if", "while").replace("x=1", "x=x+1")
    assert {("x", 2, 4), ("x", 4, 4), ("x", 4, 5)} <= links(lang, loop)


def test_comprehension_local_and_lambda_capture():
    flow = links("python", "def f(xs,x):\n ys=[x for x in xs]\n fn=lambda z: z+x\n return fn(ys)")
    assert {("x", 2, 2), ("x", 1, 3), ("z", 3, 3), ("fn", 3, 4)} <= flow
    assert ("x", 2, 3) not in flow


def test_java_resources_and_later_fields():
    flow = links("java", "class A{void f(){try(InputStream in=open()){\n use(in);\n}"
                 "catch(Exception e){log(e);}\n use(this.b);}\n int b;}")
    assert {("in", 1, 2), ("b", 5, 4)} <= flow


def test_receiver_specific_writes():
    flow = links("javascript", "function f(a,b){\n a.y=b.x;\n use(a.y,b.y);\n a=b;\n return a.y;}")
    assert ("a.y", 2, 3) in flow
    assert ("a.y", 2, 5) not in flow
    assert ("b.y", 2, 3) not in flow


def test_python_handlers_and_finally():
    code = ("from lib import run as task\ndef f(x):\n try:\n  return task(x)\n"
            " except Error as e:\n  return str(e)\n finally:\n  done(x)")
    assert {("task", 1, 4), ("e", 5, 6), ("x", 2, 8)} <= links("python", code)
    cfg = build_cfg(parse("python", code))
    lines = {n["id"]: n["start_line"] for n in cfg["nodes"]}
    assert {lines[e["source"]] for e in cfg["edges"] if e["type"] == "CFG_RETURN"} == {8}
    assert {lines[e["source"]] for e in cfg["edges"] if lines[e["target"]] == 8} == {4, 6}


def test_java_field_parameter_shadow_and_catch():
    code = ("class A { int x;\n int f(int x){\n this.x=x;\n"
            " try {return this.x;} catch(Exception e){log(e);\n return x;}\n}}")
    flow = links("java", code)
    assert {("x", 2, 3), ("x", 3, 4), ("e", 4, 4), ("x", 2, 5)} <= flow
    assert ("x", 3, 5) not in flow


@pytest.mark.parametrize("lang", ["javascript", "typescript"])
def test_async_bound_callback(lang):
    code = ("import {fn as run} from 'a';\nconst f=async (x, cb)=>{\n"
            " let y = await run(x.value);\n return cb(z=>z+y);\n};")
    assert {("run", 1, 3), ("x", 2, 3), ("cb", 2, 4), ("z", 4, 4), ("y", 3, 4)} <= links(lang, code)
    assert [u.name for u in extract_functions(code, lang)] == ["f"]
    result = extract_function(code, lang, 0, coarsen=True)
    assert isinstance(result, ExtractedFunction)
    assert result.language_metadata.function_type == "arrow_function"


@pytest.mark.parametrize("lang,source,unsafe,safe", [
    ("python", "def f(url):\n return requests.get(url, verify=False)", "False", "True"),
    ("java", "class C {void f(){ c.setHostnameVerifier((h,s)->true); }}", "true", "false"),
    ("javascript", "const f=()=>({rejectUnauthorized:false});", "false", "true"),
    ("typescript", "const f=(x:number)=>({rejectUnauthorized:false});", "false", "true"),
    ("php", "<?php function f($c){curl_setopt($c, CURLOPT_SSL_VERIFYPEER, false);}", "false", "true"),
    ("go", "package p\nfunc f(){ c:=tls.Config{InsecureSkipVerify:true} }\n", "true", "false"),
    ("rust", "fn f(){ client.danger_accept_invalid_certs(true); }", "true", "false"),
    ("csharp", "class C {void F(){h.ServerCertificateCustomValidationCallback = "
     "HttpClientHandler.DangerousAcceptAnyServerCertificateValidator;}}",
     "HttpClientHandler.DangerousAcceptAnyServerCertificateValidator", "null"),
    ("ruby", "def f(c)\n c.verify_mode = OpenSSL::SSL::VERIFY_NONE\nend", "VERIFY_NONE", "VERIFY_PEER"),
])
def test_tls_pairs(lang, source, unsafe, safe):
    def warnings(code):
        parse(lang, code)
        return [v for v in detect_rule_based_vulnerabilities(code, lang) if v["cwe"] == "CWE-295"]

    assert len(warnings(source)) == 1
    assert not warnings(source.replace(unsafe, safe))
    assert isinstance(extract_function(source, lang, 0), ExtractedFunction)


def test_template_and_comment_not_settings():
    code = "const doc = 'é rejectUnauthorized:false'; // rejectUnauthorized:false\nconst opts={rejectUnauthorized:false};"
    assert [v["line"] for v in detect_rule_based_vulnerabilities(code, "javascript") if v["cwe"] == "CWE-295"] == [2]
