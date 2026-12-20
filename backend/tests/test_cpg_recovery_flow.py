"""Source-preserving recovery and C-family flow regressions."""
import pytest

from app.services.dfg_service import build_dfg
from backend.ml.graphs.extraction import ExtractionFailure, extract_function, get_parser


@pytest.mark.parametrize("signature,annotation", [
    ("R_API int f(int x)", "R_API"),
    ("DLLIMPORT int f(int x)", "DLLIMPORT"),
    ("MONGO_EXPORT int f(int x)", "MONGO_EXPORT"),
    ("static int __init f(int x)", "__init"),
    ("static __exit void f(int x)", "__exit"),
    ("static av_cold int f(int x)", "av_cold"),
    ("int f(char __user *x)", "__user"),
])
def test_declaration_retry(signature, annotation):
    code = signature + " { /* π */ (void)x; }"
    result = extract_function(code, "c", 0)
    assert result.masked_annotations == (annotation,)
    assert result == extract_function(code, "c", 0)
    uses = [n.span for n in result.graph.nodes if n.type == "USE"]
    assert len(uses) == 1
    assert uses[0].start_byte == code.encode().rindex(b"x")


@pytest.mark.parametrize("code", [
    "R_API int f(){ return ( ; }",
    "UNKNOWN int f(){ return 0; }",
    'R_API int f(){ puts("int __user *x"); return 0; }',
    "R_API int f(){return 0;} int g(){return 0;}",
    "R_API int f(){\n#ifdef A\nreturn 1;\n}",
])
def test_no_speculative_repairs(code):
    assert isinstance(extract_function(code, "c", 0), ExtractionFailure)


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_memory_targets_and_bound_calls(language):
    code = """void f(int *p,int i,int (*cb)(int)){
        p[i]+=2;
        (*p)++;
        p[i]++;
        cb(i);
        memcpy(p,p+i,i);
        (i)++;
    }"""
    root = get_parser(language).parse(code.encode()).root_node
    assert not root.has_error
    g = build_dfg(root)
    nodes = g["nodes"]
    assert [(n["variable"], n["start_line"]) for n in nodes if n["type"]=="USE"] == [
        ("p",2),("i",2),("p",3),("p",4),("i",4),("cb",5),("i",5),
        ("p",6),("p",6),("i",6),("i",6),("i",7)]
    assert [n["variable"] for n in nodes if n["type"]=="DEF"] == ["p","i","cb","i"]
    assert len(g["edges"]) == 12


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_macro_arms_return_and_join(language):
    code = """int f(int x){
#ifdef FLAG
    return x;
#elif OTHER
    x=1;
#else
    x=2;
#endif
    return x;
}"""
    result = extract_function(code, language, 0)
    graph = result.graph
    assert result == extract_function(code, language, 0)
    assert any(n.type=="preproc_newline" for n in graph.nodes)
    assert sum(e.type=="CFG_RETURN" for e in graph.edges)==2
    assert sum(e.type=="CFG_TRUE" for e in graph.edges)==2
    assert sum(n.type=="USE" for n in graph.nodes)==2
    by_id = {n.id:n.span.start_line for n in graph.nodes if n.span}
    assert sorted((by_id[e.source],by_id[e.target]) for e in graph.edges
                  if e.type=="DEF_USE") == [(1,3),(5,9),(7,9)]
