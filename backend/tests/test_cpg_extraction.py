"""Synthetic single-function and offline JSONL extraction checks."""

import json

import pytest

from backend.ml.graphs import EdgeType, FunctionGraph, GraphRecord, NodeType
from backend.ml.graphs.extraction import ExtractedFunction, ExtractionFailure, extract_function, extract_jsonl


@pytest.mark.parametrize("language,code", [
    ("c", "/* π */ int f(int x) { if (x) x = 2; return x; }"),
    ("C++", "int f(const int& x) { if (x) return x; return 2; }"),
])
def test_function_graph_preserves_spans_and_relations(language, code):
    result = extract_function(code, language, 1)
    assert isinstance(result, ExtractedFunction)
    graph = result.graph
    assert graph.label == 1
    assert {node.graph_type for node in graph.nodes} == set(NodeType)
    assert {EdgeType.AST, EdgeType.CFG_TRUE, EdgeType.CFG_RETURN, EdgeType.DEF_USE,
            EdgeType.AST_CFG, EdgeType.AST_DFG} <= {edge.type for edge in graph.edges}
    for node in graph.nodes:
        if node.graph_type == NodeType.DFG:
            assert code.encode()[node.span.start_byte:node.span.end_byte] == b"x"
        if node.type == "FUNCTION_EXIT":
            assert node.span is None
    assert extract_function(code, language, 1) == result


def test_auto_grammar_fallback_and_empty_function():
    assert extract_function("void f(void) {}", None, 0).language == "c"
    result = extract_function("template<class T> T f(T x){return x;}", "auto", 0)
    assert isinstance(result, ExtractedFunction)
    assert result.language == "cpp"


@pytest.mark.parametrize("signature,annotations", [
    ("static av_always_inline void f(int x)", ("av_always_inline",)),
    ("static noinline void f(int x)", ("noinline",)),
    ("DLLEXPORT int DLLCALL f(int x)", ("DLLEXPORT", "DLLCALL")),
    ("int f(struct data __user *x)", ("__user",)),
])
def test_annotation_retry_preserves_byte_offsets(signature, annotations):
    code = signature + " { /* π */ (void)x; }"
    result = extract_function(code, "c", 1)
    assert isinstance(result, ExtractedFunction)
    assert result.masked_annotations == annotations
    assert any(n.span and n.span.start_byte == code.encode().rindex(b"x")
               and n.span.end_byte == n.span.start_byte + 1 for n in result.graph.nodes)
    assert extract_function(code, "c", 1) == result


@pytest.mark.parametrize("body", [
    "return x;", "int v = ; }", "return x; } void other() {}", "return x; } int other;",
    "list_entry(p, struct key, link); }",
    'puts("struct a __user *p"); }', "/* struct a __user *p */ }",
])
def test_retry_never_exports_unsafe_input(body):
    result = extract_function("static noinline void f(int x) { " + body, "c", 0)
    assert isinstance(result, ExtractionFailure)
    assert result.reason == "parse_failure"


def test_retry_rejects_dangling_edges(monkeypatch):
    from backend.ml.graphs import extraction

    original = extraction.build_cpg

    def broken(root):
        cpg = original(root)
        cpg["edges"][0]["target"] = 999999
        return cpg

    monkeypatch.setattr(extraction, "build_cpg", broken)
    result = extract_function("static noinline void f(int x) { (void)x; }", "auto", 0)
    assert isinstance(result, ExtractionFailure) and result.reason == "invalid_graph"


def test_recovery_provenance_and_original_first(tmp_path):
    code = "int f(){\n unsigned int av_unused x;\n return 0; }"
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(dict(idx=1, target=0, func=code)))
    out = tmp_path / "train"
    assert extract_jsonl(source, out, split="train", coarsen=True) == {"extracted": 1, "failed": 0}
    record = GraphRecord.model_validate_json((out / "graphs.jsonl").read_bytes())
    assert record.masked_annotations == ("av_unused",)
    clean = extract_function('int f(){puts("struct a __user *p"); return 0;}', "c", 0)
    assert isinstance(clean, ExtractedFunction) and not clean.masked_annotations


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("code", [
    "", "  ", "int f(int x);", "int f(int x) { return x;", "int f( {",
    "int f(){int n = ;}", "int a(){return 1;} int b(){return 2;}",
])
def test_malformed_or_ambiguous_input_is_not_exported(language, code):
    result = extract_function(code, language, 0)
    assert isinstance(result, ExtractionFailure)
    assert result.reason in {"empty_source", "parse_failure"}


def test_extraction_records_service_errors(monkeypatch):
    def fail(root):
        raise RecursionError("sensitive source")

    monkeypatch.setattr("backend.ml.graphs.extraction.build_cpg", fail)
    result = extract_function("void f(){}", "cpp", 0)
    assert result.reason == "cpg_failure"
    assert result.detail == "RecursionError"


def test_split_extraction_records_locations_and_continues(tmp_path):
    source = tmp_path / "functions.jsonl"
    rows = [
        {"idx": "007", "func": "int f(int x){return x;}", "target": 1},
        {"function_id": 4, "func": "int hidden(){\n return 1;\n", "target": 0, "language": "c"},
        {"func": "int f(){return 1;}", "target": 0, "split": "test"},
        {"func": "int f(){return 1;}", "target": 0, "idx": True},
        {"func": "int f(){return 1;}", "target": 0, "split": "other"},
        {"func": "template<class T> T f(T x){return x;}", "target": 0},
    ]
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    out = tmp_path / "train"
    assert extract_jsonl(source, out, split="train") == {"extracted": 2, "failed": 4}
    records = [GraphRecord.model_validate_json(line) for line in (out / "graphs.jsonl").read_bytes().splitlines()]
    assert [(r.function_id, r.split, r.language, r.graph.label) for r in records] == [
        ("007", "train", "c", 1), ("line:6", "train", "cpp", 0),
    ]
    errors = [json.loads(line) for line in (out / "failures.jsonl").read_bytes().splitlines()]
    assert [e["reason"] for e in errors] == [
        "parse_failure", "split_mismatch", "invalid_function_id", "invalid_split",
    ]
    assert (errors[0]["function_id"], errors[0]["line"], errors[0]["split"]) == (4, 2, "train")
    assert "byte column" in errors[0]["detail"] and "hidden" not in str(errors)


def test_row_split_and_invalid_source_encoding(tmp_path):
    source = tmp_path / "functions.jsonl"
    row = {"function_id": 0, "split": "valid", "target": 1, "func": "void f(){}"}
    source.write_text(json.dumps(row | {"func": "\ud800"}) + "\n" + json.dumps(row), encoding="utf-8")
    out = tmp_path / "graphs"
    assert extract_jsonl(source, out) == {"extracted": 1, "failed": 1}
    result = GraphRecord.model_validate_json((out / "graphs.jsonl").read_bytes())
    assert (result.function_id, result.split, result.line) == (0, "valid", 2)
    assert json.loads((out / "failures.jsonl").read_bytes())["reason"] == "invalid_encoding"


def test_analysis_failure_does_not_abort_batch(tmp_path, monkeypatch):
    from backend.ml.graphs import extraction

    original = extraction.build_cpg

    def analyze(root):
        if b"broken" in root.text:
            raise RuntimeError("sensitive source")
        return original(root)

    monkeypatch.setattr(extraction, "build_cpg", analyze)
    source = tmp_path / "functions.jsonl"
    source.write_text("\n".join(
        json.dumps({"idx": i, "func": f"void {name}(){{}}", "target": 0})
        for i, name in enumerate(("broken", "ok"))
    ), encoding="utf-8")
    out = tmp_path / "graphs"
    assert extract_jsonl(source, out, split="test") == {"extracted": 1, "failed": 1}
    failure = json.loads((out / "failures.jsonl").read_bytes())
    assert (failure["function_id"], failure["reason"], failure["detail"]) == (0, "cpg_failure", "RuntimeError")
    assert GraphRecord.model_validate_json((out / "graphs.jsonl").read_bytes()).function_id == 1


def test_stream_records_failures_and_continues_without_overwriting(tmp_path):
    source = tmp_path / "synthetic.jsonl"
    rows = [
        {"idx": 4, "func": "int f(){return 1;}", "target": 0},
        {"idx": 5, "func": "int unfinished(){", "target": 1},
        {"idx": 6, "func": "void g(){}", "target": 2},
        {"idx": 7, "func": "void g(){}", "target": 1, "language": "java"},
        {"idx": 8, "func": "int g(int& x){return x;}", "target": 1, "language": "cpp"},
    ]
    original = b"{broken\n\n" + b"\n".join(json.dumps(row).encode() for row in rows)
    source.write_bytes(original)
    output = tmp_path / "results"
    assert extract_jsonl(source, output) == {"extracted": 2, "failed": 4}
    graphs = [json.loads(line) for line in (output / "graphs.jsonl").read_text().splitlines()]
    assert [(row["line"], row["idx"], row["language"]) for row in graphs] == [(3, 4, "c"), (7, 8, "cpp")]
    assert [FunctionGraph.model_validate(row["graph"]).label for row in graphs] == [0, 1]
    log = (output / "failures.jsonl").read_text()
    assert "unfinished" not in log
    assert [(r["line"], r["reason"]) for r in map(json.loads, log.splitlines())] == [
        (1, "invalid_record"), (4, "parse_failure"), (5, "invalid_label"), (6, "unsupported_language"),
    ]
    with pytest.raises(FileExistsError):
        extract_jsonl(source, output)
    assert source.read_bytes() == original
