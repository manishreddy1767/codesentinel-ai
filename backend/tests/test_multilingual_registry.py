"""Offline routing and serialization using synthetic functions only."""

import json

import pytest
from pydantic import ValidationError

from app.language_registry import (
    LANGUAGES,
    PRIMEVUL_LANGUAGES,
    detect_language,
    grammar_for,
    language_for_path,
    ml_supported,
    normalize_language,
    rule_profile,
)
from app.services.analyzer import analyze_code
from app.services.language_service import detect_language as legacy_detect
from app.services.ml_service import extract_functions
from backend.ml.graphs import (
    RELATION_IDS,
    REVERSE_RELATION_IDS,
    GraphRecord,
    ShardedGraphDataset,
    encode_edges,
)
from backend.ml.graphs.extraction import ExtractedFunction, ExtractionFailure, extract_function, extract_shards

SAMPLES = {
    "c": "int main(int n){return n;}",
    "cpp": "int f(int n){return std::abs(n);}",
    "python": "def f(n):\n    return n\n",
    "javascript": "function f(n) {return n;}",
    "typescript": "function f(n: number): number {return n;}",
    "java": "public class A { int f(int n){return n;} }",
    "go": "package main\nfunc f(n int) int { return n }\n",
    "rust": "fn f(n: i32) -> i32 { n }",
    "csharp": "using System; class A { int F(int n){return n;} }",
    "php": "function f($n) {return $n;}",
    "ruby": "def f(n)\n  n\nend\n",
    "kotlin": "fun f(n: Int): Int { return n }\n",
    "swift": "func f(_ n: Int) -> Int { return n }\n",
}


@pytest.mark.parametrize("lang", SAMPLES)
def test_registry_graph_and_model_routes(lang):
    spec = LANGUAGES[lang]
    code = SAMPLES[lang]
    assert legacy_detect(code) == detect_language(code) == lang
    for alias in (lang, *spec.aliases):
        assert normalize_language(alias.upper()) == lang
        assert grammar_for(alias, code) == grammar_for(lang, code)
        assert rule_profile(alias) == spec.rule_profile
    for ext in spec.extensions:
        assert language_for_path("folder/X" + ext.upper()) == lang
        assert detect_language("print(1)", filename="x" + ext) == lang
    assert ml_supported(lang, [lang]) == (lang in ("c", "cpp"))
    assert ml_supported(lang, [lang], frozen_graph=True) == (lang in ("c", "cpp"))
    assert ml_supported(lang, PRIMEVUL_LANGUAGES) == (lang in ("c", "cpp"))
    assert analyze_code(code, lang)["language"] == lang
    for compact in (False, True):
        result = extract_function(code, lang, 1, coarsen=compact)
        assert isinstance(result, ExtractedFunction), result
        graph = result.graph
        assert {"AST", "CFG", "DEF_USE", "AST_DFG", "AST_CFG"} <= {e.type for e in graph.edges}
        assert all(n.span is None or n.span.end_byte <= len(code.encode()) for n in graph.nodes)
        assert all(0 <= e.relation_id < 34 for e in encode_edges(graph, add_reverse=True))
        record = GraphRecord(function_id=lang, split="valid", **result.model_dump())
        assert GraphRecord.model_validate_json(record.model_dump_json()) == record
        if spec.c_family:
            assert "language_metadata" not in record.model_dump()
        else:
            assert record.language_metadata.data_flow == (
                "reaching_definitions" if spec.id in {"python", "java", "javascript", "typescript"} else "source_order"
            )
            assert record.language_metadata.function_type in spec.function_nodes


def test_mixed_shards_and_metadata(tmp_path):
    assert set(SAMPLES) == set(LANGUAGES)
    src = tmp_path / "mix.jsonl"
    rows = [dict(idx=i, language=k, func=v, target=0) for i, (k, v) in enumerate(SAMPLES.items())]
    rows.extend(
        [
            dict(idx=111, func="def f(): pass", target=1),
            dict(idx=112, language="unknown", func="def f(): pass", target=0),
        ]
    )
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dst = tmp_path / "valid"
    stats = extract_shards(src, dst, split="valid", language="multilingual", shard_size=3)
    assert stats["extracted"] == 13 and stats["failed"] == 2
    dataset = ShardedGraphDataset(dst, split="valid")
    assert [r.language for r in dataset] == list(SAMPLES)
    row = dataset[2].model_dump()
    for key, value in [("grammar", "bad"), ("function_type", "method"), ("data_flow", "invalid")]:
        with pytest.raises(ValidationError):
            GraphRecord.model_validate({**row, "language_metadata": {**row["language_metadata"], key: value}})


def test_variants_and_legacy_relations():
    assert not ml_supported("c", None)
    assert ml_supported("c++", "C,CPP", frozen_graph=True)
    assert grammar_for("tsx", "const el = <div/>")[1] == "language_tsx"
    assert grammar_for("php", "<?php echo 1;")[1] == "language_php"
    assert grammar_for("php", "echo 1;")[1] == "language_php_only"
    assert detect_language("") == "unknown"
    assert not ml_supported("unknown", ["unknown"])
    assert [u.name for u in extract_functions("function a(){} function b(){}", "JS")] == ["a", "b"]
    assert isinstance(extract_function("def bad(:", "py", 1), ExtractionFailure)
    assert isinstance(extract_function("def a(): pass\ndef b(): pass", "py", 1), ExtractionFailure)
    kinds = "AST CFG CFG_TRUE CFG_FALSE CFG_LOOP_BACK CFG_BREAK CFG_CONTINUE CFG_RETURN CFG_THROW CFG_EXCEPTION CFG_CASE CFG_DEFAULT CFG_FALLTHROUGH CFG_GOTO DEF_USE AST_CFG AST_DFG".split()
    assert dict(RELATION_IDS) == {k: i for i, k in enumerate(kinds)}
    assert dict(REVERSE_RELATION_IDS) == {k: i + 17 for i, k in enumerate(kinds)}


@pytest.mark.parametrize(
    "lang,code",
    [
        ("go", "package main\nfunc f(n int) int {goto done; done: return n}\n"),
        ("php", "function f($n){goto done; done: return $n;}"),
        ("cs", "class A { int F(int n){goto done; done: return n;} }"),
    ],
)
def test_jump_context_in_function_subtrees(lang, code):
    result = extract_function(code, lang, 0)
    assert "CFG_GOTO" in {edge.type for edge in result.graph.edges}


def test_grammar_metadata_and_unicode():
    code = "function f(n: number){return <div>π{n}</div>;}"
    result = extract_function(code, "tsx", 0)
    assert result.language_metadata.grammar.endswith(".language_tsx")
    assert max(n.span.end_byte for n in result.graph.nodes if n.span) == len(code.encode())
    assert extract_function("<?php " + SAMPLES["php"], "php", 0).language_metadata.grammar.endswith(".language_php")
    assert extract_function(SAMPLES["php"], "php", 0).language_metadata.grammar.endswith(".language_php_only")
