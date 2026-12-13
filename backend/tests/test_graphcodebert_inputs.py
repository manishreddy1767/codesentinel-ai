"""Synthetic GraphCodeBERT connectivity checks. No model downloads."""

from types import SimpleNamespace

import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from backend.ml.embeddings.graphcodebert import DFGAlignment, build_graph_inputs

TOKENIZER = SimpleNamespace(pad_token_id=1, unk_token_id=3)


@pytest.fixture
def alignment():
    # BOS, two definition pieces, unrelated token, use, EOS, then DEF and USE nodes.
    return DFGAlignment([0, 7, 8, 9, 7, 2], [12, 19], [(1, 3), (4, 5)], [[], [0]])


def test_graph_positions_and_global_attention(alignment):
    data = build_graph_inputs(alignment, TOKENIZER, max_length=10, pad_to_max_length=True)
    assert data.input_ids.tolist() == [0, 7, 8, 9, 7, 2, 3, 3, 1, 1]
    assert data.position_idx.tolist() == [2, 3, 4, 5, 6, 7, 0, 0, 1, 1]
    mask = data.attention_mask
    assert mask[:6, :6].all()
    assert mask[[0, 5], :8].all()
    assert not mask[8:, :].any()
    assert not mask[:, 8:].any()


def test_only_aligned_token_node_links_are_bidirectional(alignment):
    mask = build_graph_inputs(alignment, TOKENIZER).attention_mask
    expected = torch.tensor([[True, True, False, False], [False, False, False, True]])
    assert torch.equal(mask[6:, 1:5], expected)
    assert torch.equal(mask[1:5, 6:], expected.T)
    assert not mask[6:, [0, 5]].any()


def test_use_attends_to_definition_only_in_dependency_direction(alignment):
    mask = build_graph_inputs(alignment, TOKENIZER).attention_mask
    assert mask[6:, 6:].tolist() == [[False, False], [True, False]]


def test_node_embeddings_average_only_aligned_pieces(alignment):
    data = build_graph_inputs(alignment, TOKENIZER)
    table = torch.nn.Embedding(10, 4)
    inputs = data.encoder_inputs(table)
    vectors = inputs["inputs_embeds"][0]
    torch.testing.assert_close(vectors[:6], table(data.input_ids[:6]))
    torch.testing.assert_close(vectors[6], table.weight[7:9].mean(0))
    torch.testing.assert_close(vectors[7], table.weight[7])
    assert torch.equal(inputs["position_ids"][0], data.position_idx)
    assert torch.equal(inputs["attention_mask"][0, 0] == 0, data.attention_mask)


def test_prunes_dependencies_to_nodes_outside_budget(alignment):
    alignment.dfg_to_dfg[0] = [1]
    data = build_graph_inputs(alignment, TOKENIZER, max_length=7)
    assert data.node_ids == [12]
    assert data.attention_mask[6].nonzero().flatten().tolist() == [1, 2]
    plain = build_graph_inputs(alignment, TOKENIZER, max_length=6)
    assert plain.node_ids == []
    assert plain.attention_mask.all()
    with pytest.raises(ValueError, match="max_length"):
        build_graph_inputs(alignment, TOKENIZER, max_length=5)


@torch.inference_mode()
def test_encoder_respects_graph_attention(alignment):
    config = RobertaConfig(
        vocab_size=10, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, attn_implementation="eager",
    )
    model = RobertaModel(config, add_pooling_layer=False).eval()
    data = build_graph_inputs(alignment, TOKENIZER, max_length=10, pad_to_max_length=True)
    result = model(**data.encoder_inputs(model.get_input_embeddings()), output_attentions=True)
    assert torch.isfinite(result.last_hidden_state).all()
    for head in result.attentions[0][0]:
        assert torch.equal(head[:8] > 0, data.attention_mask[:8])
