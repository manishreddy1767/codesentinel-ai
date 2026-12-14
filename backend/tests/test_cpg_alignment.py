"""Offline CPG contextual-token checks with a byte-level tokenizer."""

import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import AutoTokenizer, RobertaTokenizerFast

from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
from backend.ml.embeddings.graphcodebert_chunking import chunk_graph_function
from backend.ml.graphs import FunctionGraph
from backend.ml.graphs.extraction import extract_function


@pytest.fixture(scope="module")
def tokenizer():
    tokens = ["<s>", "</s>", "<unk>", "<pad>", "<mask>", *sorted(ByteLevel.alphabet())]
    return RobertaTokenizerFast(vocab={t: i for i, t in enumerate(tokens)}, merges=[])


def graph(*spans):
    nodes = []
    for i, span in enumerate(spans):
        if span is None:
            nodes.append(dict(id=100-i, graph_type="CFG", type="FUNCTION_EXIT"))
        else:
            nodes.append(dict(id=100-i, graph_type="AST", type="identifier",
                              span=dict(start_byte=span[0], end_byte=span[1], start_line=1, end_line=1)))
    return FunctionGraph(label=0, nodes=nodes)


def decode(tokenizer, result, row):
    return tokenizer.decode([result.chunks[c].input_ids[p] for c, p in row.tokens])


def test_unicode_pieces_repeated_tokens_and_sparse_ids(tokenizer):
    code = "π🙂fooπfoo"
    result = align_cpg_to_bpe(code, graph((2, 6), (6, 9), (11, 14), (0, 2)), tokenizer)
    assert [n.node_id for n in result.nodes] == [100, 99, 98, 97]
    assert [decode(tokenizer, result, n) for n in result.nodes] == ["🙂", "foo", "foo", "π"]
    assert len(result.nodes[0].tokens) == 4
    assert result.nodes[1].tokens != result.nodes[2].tokens
    assert not result.truncated


def test_overlap_keeps_most_context_once_and_pools_hidden_states(tokenizer):
    result = align_cpg_to_bpe("abcdefgh", graph((0, 8), (3, 5), None, (4, 4)), tokenizer,
                              max_length=8, overlap=4)
    assert len(result.chunks) == 2
    whole, middle, synthetic, empty = result.nodes
    assert whole.tokens == ((0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (1, 5), (1, 6))
    assert middle.tokens == ((0, 4), (1, 3))
    assert synthetic.tokens == empty.tokens == ()
    assert not any(n.truncated for n in result.nodes)
    states = torch.arange(20, dtype=torch.float).reshape(2, 10, 1).requires_grad_()
    pooled = result.pool(states)
    assert pooled[:, 0].tolist() == [8.5, 8.5, 0, 0]
    pooled.sum().backward()
    assert torch.count_nonzero(states.grad) == 8
    with pytest.raises(ValueError, match="contextual states"):
        result.pool(states[:1])


def test_chunk_cap_partial_and_fully_truncated_spans(tokenizer):
    result = align_cpg_to_bpe("abcdefghij", graph((0, 2), (3, 8), (8, 10), None), tokenizer,
                              max_length=7, overlap=1, max_chunks=1)
    assert result.truncated
    assert [n.truncated for n in result.nodes] == [False, True, True, False]
    assert [decode(tokenizer, result, n) for n in result.nodes] == ["ab", "de", "", ""]
    assert result.pool(torch.ones(1, 7, 2)).tolist() == [[1, 1], [1, 1], [0, 0], [0, 0]]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_real_cpg_uses_encoder_windows_and_excludes_graph_positions(tokenizer, language):
    code = "/* π */ int f(int count){\r\n count++; return count; }"
    g = extract_function(code, language, 1, coarsen=True).graph
    options = dict(max_length=16, overlap=5, max_chunks=16)
    result = align_cpg_to_bpe(code, g, tokenizer, **options)
    assert not result.truncated and len(result.chunks) > 1
    assert any(c.node_ids for c in result.chunks)
    by_id = {n.id: n for n in g.nodes}
    for row in result.nodes:
        for c, pos in row.tokens:
            assert 0 < pos < len(result.chunks[c].input_ids) - 1
        if by_id[row.node_id].graph_type == "DFG":
            assert decode(tokenizer, result, row) == "count"
    assert result.nodes[0].tokens
    assert len(result.nodes[0].tokens) == len(set(result.nodes[0].tokens))


def test_external_dfg_matches_original_chunker_when_identifier_is_cut(tokenizer):
    code = "aaabcdefghij"
    dfg = {"nodes": [dict(id=44, variable="abcdefghij", start_byte=2, end_byte=12)], "edges": []}
    options = dict(max_length=8, overlap=0, max_chunks=2)
    result = align_cpg_to_bpe(code, graph((2, 12)), tokenizer, dfg=dfg, **options)
    assert (result.chunks, result.truncated) == chunk_graph_function(code, dfg, tokenizer, **options)
    assert result.nodes[0].truncated
    assert decode(tokenizer, result, result.nodes[0]) == "abcdef"


def test_empty_source_and_out_of_bounds(tokenizer):
    result = align_cpg_to_bpe("", graph(None, (0, 0)), tokenizer)
    assert all(not n.tokens and not n.truncated for n in result.nodes)
    with pytest.raises(ValueError, match="source bytes"):
        align_cpg_to_bpe("a", graph((0, 2)), tokenizer)


def test_cached_graphcodebert_tokenizer_matches_contextual_identifier_positions():
    try:
        tokenizer = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base", local_files_only=True)
    except OSError:
        pytest.skip("GraphCodeBERT tokenizer is not cached")
    code = "/* π🙂 */ int f(int input_count) { " + "input_count++; " * 6 + "return input_count; }"
    g = extract_function(code, "cpp", 0, coarsen=True).graph
    result = align_cpg_to_bpe(code, g, tokenizer, max_length=24, overlap=6, max_chunks=16)
    assert len(result.chunks) > 1 and not result.truncated
    identifiers = [row for node, row in zip(g.nodes, result.nodes, strict=True) if node.graph_type == "DFG"]
    assert len(identifiers) == 14
    assert len({row.tokens for row in identifiers}) == 8
    assert all(decode(tokenizer, result, row).strip() == "input_count" for row in identifiers)
