"""Frozen node encoding on synthetic functions with a tiny offline encoder."""

import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
from backend.ml.embeddings.graphcodebert import build_graph_inputs
from backend.ml.embeddings.node_embeddings import FrozenGraphCodeBERT
from backend.ml.graphs import FunctionGraph
from backend.ml.graphs.extraction import extract_function


@pytest.fixture
def model():
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", *sorted(ByteLevel.alphabet())]
    tokenizer = RobertaTokenizerFast(vocab={t: i for i, t in enumerate(tokens)}, merges=[])
    config = RobertaConfig(vocab_size=len(tokens), hidden_size=12, intermediate_size=24,
                           num_attention_heads=2, num_hidden_layers=1, hidden_dropout_prob=0.5)
    encoder = RobertaModel(config, add_pooling_layer=False)
    return FrozenGraphCodeBERT(encoder, tokenizer, device="cpu", chunk_batch_size=2)


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_contextual_means_and_bounded_inference(model, language):
    code = "/* π */ int f(int x){ x++; x += 2; x++; return x; }"
    graph = extract_function(code, language, 0, coarsen=True).graph
    options = dict(max_length=18, overlap=5, max_chunks=16)
    aligned = align_cpg_to_bpe(code, graph, model.tokenizer, **options)
    assert len(aligned.chunks) > 2 and not aligned.truncated
    assert all(not p.requires_grad for p in model.encoder.parameters())
    batches = []

    def check(module, args, kwargs):
        assert not module.training and torch.is_inference_mode_enabled()
        batches.append(kwargs["inputs_embeds"].size(0))

    handle = model.encoder.register_forward_pre_hook(check, with_kwargs=True)
    try:
        result = model.encode(code, graph, **options)
    finally:
        handle.remove()
    assert max(batches) == 2 and sum(batches) == len(aligned.chunks)
    assert result.node_ids == tuple(n.id for n in graph.nodes)
    assert result.embeddings.shape == (len(graph.nodes), 12)
    assert result.embeddings.device.type == "cpu" and not result.embeddings.requires_grad
    assert not result.truncated and not result.truncated_mask.any()
    assert result.matched.any() and not result.matched.all()
    assert result.token_counts.tolist() == [len(n.tokens) for n in aligned.nodes]

    # Independently encode each unpadded window and average each visible
    # source piece once, even when a span crosses multiple windows.
    states = []
    with torch.inference_mode():
        for chunk in aligned.chunks:
            inputs = build_graph_inputs(chunk, model.tokenizer, max_length=18)
            args = inputs.encoder_inputs(model.encoder.get_input_embeddings())
            states.append(model.encoder(**args).last_hidden_state[0])
        for row, node in zip(result.embeddings, aligned.nodes, strict=True):
            if node.tokens:
                expected = torch.stack([states[c][p] for c, p in node.tokens]).mean(0)
                torch.testing.assert_close(row, expected, atol=1e-5, rtol=1e-5)
            else:
                assert not row.count_nonzero()

    other = graph.model_copy(update={"label": 1})
    torch.testing.assert_close(model.encode(code, other, **options).embeddings, result.embeddings)


def test_truncated_and_synthetic_nodes_are_distinguishable(model):
    code = "int f(int x){return x;}"
    graph = extract_function(code, "c", 1).graph
    result = model.encode(code, graph, max_length=9, max_chunks=1)
    assert result.truncated
    assert (result.matched & result.truncated_mask).any()
    assert (~result.matched & result.truncated_mask).any()
    exit_row = next(i for i, node in enumerate(graph.nodes) if node.type == "FUNCTION_EXIT")
    assert not result.matched[exit_row] and not result.truncated_mask[exit_row]
    assert not result.embeddings[~result.matched].count_nonzero()
    assert torch.isfinite(result.embeddings).all()


def test_all_missing_spans_skip_encoder(model, monkeypatch):
    graph = FunctionGraph(label=0, nodes=[dict(id=77, graph_type="CFG", type="FUNCTION_EXIT")])
    monkeypatch.setattr(model.encoder, "forward", lambda **kwargs: pytest.fail("unexpected encoder call"))
    result = model.encode("void f(){}", graph)
    assert result.node_ids == (77,)
    assert result.matched.tolist() == [False]
    assert result.token_counts.tolist() == [0]
    assert torch.equal(result.embeddings, torch.zeros(1, 12))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_reject_invalid_batch_size(size):
    with pytest.raises(ValueError, match="chunk_batch_size"):
        FrozenGraphCodeBERT(None, None, chunk_batch_size=size)
