"""Offline alignment checks with synthetic C/C++ and the existing DFG builder."""

import pytest
from tokenizers.pre_tokenizers import ByteLevel
from transformers import AutoTokenizer, RobertaTokenizerFast

from app.services.dfg_service import build_dfg
from app.services.parser_service import get_parser
from backend.ml.embeddings.graphcodebert import align_dfg_to_bpe
from backend.ml.embeddings.graphcodebert_chunking import chunk_graph_function


@pytest.fixture(scope="module", params=["byte_bpe", "graphcodebert"])
def tokenizer(request):
    if request.param == "byte_bpe":
        tokens = ["<s>", "</s>", "<unk>", "<pad>", "<mask>", *sorted(ByteLevel.alphabet())]
        return RobertaTokenizerFast(vocab={t: i for i, t in enumerate(tokens)}, merges=[])
    try:
        return AutoTokenizer.from_pretrained("microsoft/graphcodebert-base", local_files_only=True)
    except OSError:
        pytest.skip("GraphCodeBERT tokenizer is not cached")


def graph(code, language="c"):
    return build_dfg(get_parser(language).parse(code.encode()).root_node)


@pytest.mark.parametrize("language,code", [
    ("c", "/* π */ int f(int input_count){ return input_count + input_count; }"),
    ("cpp", "int f(const int& input_count) {\r\n  return input_count * input_count; }"),
])
def test_repeated_subwords_and_dependencies(tokenizer, language, code):
    dfg = graph(code, language)
    aligned = align_dfg_to_bpe(code, dfg, tokenizer)
    assert aligned.input_ids == tokenizer(code)["input_ids"]
    assert aligned.dfg_to_dfg == [[], [0], [0]]
    assert len(set(aligned.dfg_to_code)) == 3
    for start, end in aligned.dfg_to_code:
        assert 0 < start < end - 1 < len(aligned.input_ids) - 1
        assert tokenizer.decode(aligned.input_ids[start:end]).strip() == "input_count"


def test_reassignment_reindexes_dependencies_in_source_order(tokenizer):
    code = "int f(int x){ x = x + 1; return x; }"
    dfg = graph(code)
    aligned = align_dfg_to_bpe(code, dfg, tokenizer)
    assert aligned.dfg_to_dfg == [[], [], [0], [1]]
    assert [dfg["nodes"][i]["type"] for i in aligned.node_ids] == ["DEF", "DEF", "USE", "USE"]


def test_partial_identifier_is_removed(tokenizer):
    code = "int f(int long_value){ return long_value; }"
    dfg = graph(code)
    full = align_dfg_to_bpe(code, dfg, tokenizer)
    limit = full.dfg_to_code[1][1]
    short = align_dfg_to_bpe(code, dfg, tokenizer, max_length=limit)
    assert short.input_ids == tokenizer(code, truncation=True, max_length=limit)["input_ids"]
    assert short.dfg_to_code == full.dfg_to_code[:1]
    assert short.dfg_to_dfg == [[]]


def test_empty_graph_and_mismatched_source(tokenizer):
    code = "int f(){ return 0; }"
    aligned = align_dfg_to_bpe(code, graph(code), tokenizer)
    assert aligned.node_ids == aligned.dfg_to_code == aligned.dfg_to_dfg == []
    with pytest.raises(ValueError, match="source bytes"):
        align_dfg_to_bpe(code, graph("int f(int x){ return x; }"), tokenizer)


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_windowed_identifiers_match_original_source(tokenizer, language):
    code = "int f(int input_count) { " + "input_count += 1; " * 6 + "return input_count; }"
    dfg = graph(code, language)
    chunks, truncated = chunk_graph_function(code, dfg, tokenizer, max_length=32, overlap=8, max_chunks=16)
    assert not truncated and len(chunks) > 1
    assert {i for chunk in chunks for i in chunk.node_ids} == {n["id"] for n in dfg["nodes"]}
    for chunk in chunks:
        assert len(chunk.input_ids) + len(chunk.node_ids) <= 32
        for i, (left, right) in enumerate(chunk.dfg_to_code):
            assert tokenizer.decode(chunk.input_ids[left:right]).strip() == "input_count"
            sources = {edge["source"] for edge in dfg["edges"] if edge["target"] == chunk.node_ids[i]}
            assert {chunk.node_ids[j] for j in chunk.dfg_to_dfg[i]} == sources.intersection(chunk.node_ids)
