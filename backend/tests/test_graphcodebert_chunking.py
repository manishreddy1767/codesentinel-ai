"""Boundary and graph integrity checks on synthetic BPE sequences."""

from types import SimpleNamespace

import pytest

from backend.ml.embeddings.graphcodebert import DFGAlignment, build_graph_inputs
from backend.ml.embeddings.graphcodebert_chunking import build_graph_chunks

TOKENIZER = SimpleNamespace(pad_token_id=1, unk_token_id=3)


def plain(size):
    return DFGAlignment([0, *range(4, 4 + size), 2], [], [], [])


@pytest.mark.parametrize("size, lengths", [(0, [2]), (510, [512]), (511, [512, 5]), (1018, [512, 512])])
def test_context_and_no_overlap_only_tail(size, lengths):
    full = plain(size)
    chunks, truncated = build_graph_chunks(full, max_length=512, max_chunks=2, overlap=2)
    assert not truncated
    assert [len(c.input_ids) for c in chunks] == lengths
    assert all(c.input_ids[0] == 0 and c.input_ids[-1] == 2 for c in chunks)
    if len(chunks) == 2:
        assert chunks[0].input_ids[-3:-1] == chunks[1].input_ids[1:3]
        assert chunks[0].input_ids[:-1] + chunks[1].input_ids[3:] == full.input_ids


def test_exact_model_limit_with_nodes_and_one_token_overflow():
    full = DFGAlignment(plain(508).input_ids, [7, 8], [(1, 2), (507, 509)], [[], [0]])
    (chunk,), truncated = build_graph_chunks(full, max_length=512, max_chunks=1)
    assert chunk == full and not truncated
    assert build_graph_inputs(chunk, TOKENIZER).attention_mask.shape == (512, 512)
    full.input_ids.insert(-1, 42)
    (first,), truncated = build_graph_chunks(full, max_length=512, max_chunks=1)
    assert first == chunk and truncated
    (_, last), truncated = build_graph_chunks(full, max_length=512, overlap=2, max_chunks=2)
    assert not truncated and last.input_ids[-2:] == [42, 2]
    assert last.node_ids == [8] and last.dfg_to_dfg == [[]]


def test_dfg_budget_and_dependency_remapping():
    full = DFGAlignment(plain(8).input_ids, [10, 30, 50], [(1, 2), (4, 5), (6, 8)], [[], [0], [0, 1]])
    chunks, truncated = build_graph_chunks(full, max_length=9, overlap=2)
    assert not truncated
    first, second = chunks
    assert first.node_ids == [10, 30]
    assert first.dfg_to_dfg == [[], [0]]
    assert second.node_ids == [30, 50]
    assert second.dfg_to_code == [(1, 2), (3, 5)]
    assert second.dfg_to_dfg == [[], [0]]
    for chunk in chunks:
        data = build_graph_inputs(chunk, TOKENIZER, max_length=9)
        assert data.input_ids.numel() == 9
        assert data.attention_mask[8, 7]
        assert data.node_ids == chunk.node_ids


def test_cut_identifier_is_whole_in_next_window():
    full = DFGAlignment(plain(7).input_ids, [9], [(4, 7)], [[]])
    (first, second), truncated = build_graph_chunks(full, max_length=7, overlap=0)
    assert not truncated
    assert first.node_ids == []
    assert second.dfg_to_code == [(1, 4)]
    assert second.input_ids[1:4] == full.input_ids[4:7]


def test_chunk_cap_and_progress_when_overlap_exceeds_window():
    chunks, truncated = build_graph_chunks(plain(8), max_length=6, overlap=10, max_chunks=2)
    assert truncated
    assert [c.input_ids[1] for c in chunks] == [4, 5]


def test_shared_span_and_minimum_context():
    full = DFGAlignment(plain(1).input_ids, [5, 6], [(1, 2), (1, 2)], [[], [0]])
    (chunk,), truncated = build_graph_chunks(full, max_length=5)
    assert chunk == full and not truncated
    (chunk,), truncated = build_graph_chunks(full, max_length=3)
    assert truncated and chunk == plain(1)


@pytest.mark.parametrize("options", [{"max_length": 2}, {"max_length": 513}, {"overlap": -1}, {"max_chunks": 0}])
def test_invalid_limits(options):
    with pytest.raises(ValueError):
        build_graph_chunks(plain(1), **options)
