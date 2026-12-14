"""Offline classifier tests using a small random RoBERTa and synthetic chunks."""

from types import SimpleNamespace

import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from backend.ml.embeddings.graphcodebert import DFGAlignment, build_graph_inputs
from backend.ml.models.codebert_classifier import HierarchicalCodeBERTClassifier
from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier
from backend.ml.models.graphcodebert_dataset import collate_graphcodebert

TOKENIZER = SimpleNamespace(pad_token_id=1, unk_token_id=3)
GRAPH = DFGAlignment([0, 4, 5, 6, 4, 2], [11, 13], [(1, 3), (4, 5)], [[], [0]])
PLAIN = DFGAlignment([0, 8, 2], [], [], [])


def model_for(chunk_pooling, function_pooling, checkpointing=False):
    config = RobertaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_attention_heads=2,
        num_hidden_layers=2, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    return HierarchicalGraphCodeBERTClassifier(
        encoder=RobertaModel(config, add_pooling_layer=False),
        chunk_pooling=chunk_pooling, function_pooling=function_pooling,
        dropout=0.0, chunk_micro_batch=2, gradient_checkpointing=checkpointing,
    )


def batch_for(*functions):
    items = [{"chunks": chunks, "target": i % 2} for i, chunks in enumerate(functions)]
    batch = collate_graphcodebert(items, tokenizer=TOKENIZER)
    inputs = {key: batch[key] for key in ("input_ids", "attention_mask", "position_idx", "function_index")}
    return inputs, batch["targets"]


@pytest.mark.parametrize("chunk_pooling", ["cls", "mean"])
@pytest.mark.parametrize("function_pooling", ["mean", "max", "attention"])
def test_per_function_logits_and_gradients(chunk_pooling, function_pooling):
    model = model_for(chunk_pooling, function_pooling, checkpointing=function_pooling == "attention")
    inputs, targets = batch_for([GRAPH, PLAIN], [GRAPH])
    logits = model(**inputs, batch_size=2)
    assert logits.shape == targets.shape == (2,)
    assert torch.isfinite(logits).all()
    torch.nn.functional.binary_cross_entropy_with_logits(logits, targets).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert model.classifier.weight.grad.abs().sum() > 0
    assert model.encoder.encoder.layer[0].attention.self.value.weight.grad.abs().sum() > 0
    if model.attention is not None:
        assert model.attention[-1].weight.grad.abs().sum() > 0


@torch.no_grad()
def test_microbatch_and_padding_preserve_function_scores():
    model = model_for("mean", "attention").eval()
    inputs, _ = batch_for([GRAPH, PLAIN], [PLAIN])
    expected = model(**inputs)
    model.chunk_micro_batch = 1
    first, _ = batch_for([GRAPH, PLAIN])
    second, _ = batch_for([PLAIN])
    separate = torch.cat([model(**first), model(**second)])
    torch.testing.assert_close(expected, separate)
    torch.testing.assert_close(model.predict_proba(**inputs), expected.sigmoid())
    assert model(**second).shape == (1,)


def test_graph_links_and_node_gradients_reach_encoder():
    model = model_for("mean", "mean")
    inputs, _ = batch_for([GRAPH])
    seen = {}

    def capture(module, args, kwargs):
        seen.update(kwargs)

    handle = model.encoder.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        logits = model(**inputs)
    finally:
        handle.remove()
    mask = seen["attention_mask"][0, 0]
    assert mask[7, 6] == 0 and mask[6, 7] < 0
    assert mask[6, 1] == 0 and mask[6, 3] < 0
    table = model.encoder.get_input_embeddings()
    vectors = seen["inputs_embeds"]
    torch.testing.assert_close(vectors[0, 6], table.weight[4:6].mean(0))
    gradients = torch.autograd.grad(logits.sum(), vectors)[0]
    assert gradients[0, 6:].abs().sum() > 0
    graph = build_graph_inputs(GRAPH, TOKENIZER)
    node = graph.encoder_inputs(table)["inputs_embeds"][0, 6]
    node.sum().backward()
    torch.testing.assert_close(table.weight.grad[4:6], torch.full_like(table.weight.grad[4:6], 0.5))
    assert table.weight.grad[3].count_nonzero() == 0


@pytest.mark.parametrize("chunk_pooling", ["cls", "mean"])
@pytest.mark.parametrize("function_pooling", ["mean", "max", "attention"])
@torch.no_grad()
def test_function_embeddings_follow_ownership_and_reproduce_logits(chunk_pooling, function_pooling):
    model = model_for(chunk_pooling, function_pooling).eval()
    inputs, _ = batch_for([GRAPH, PLAIN], [PLAIN])
    # Interleave functions and put function 1 first across micro-batch boundaries.
    mixed = {key: value[[2, 0, 1]] for key, value in inputs.items()}
    vectors = model.encode_functions(**mixed, batch_size=2)
    assert vectors.shape == (2, model.hidden_size)
    assert vectors.isfinite().all()
    model.chunk_micro_batch = 1
    first = model.encode_functions(**batch_for([GRAPH, PLAIN])[0])
    second = model.encode_functions(**batch_for([PLAIN])[0])
    assert second.shape == (1, model.hidden_size)
    torch.testing.assert_close(vectors, torch.cat([first, second]))
    logits = model.classifier(vectors).squeeze(-1)
    torch.testing.assert_close(model(**inputs), logits)
    torch.testing.assert_close(model.predict_proba(**inputs), logits.sigmoid())


def test_fusion_gradients_bypass_standalone_dropout_and_head():
    model = model_for("mean", "attention", checkpointing=True).train()
    model.dropout.p = 1.0
    inputs, _ = batch_for([GRAPH, PLAIN], [GRAPH])
    vectors = model.encode_functions(**inputs)
    assert vectors.requires_grad and vectors.count_nonzero()
    vectors[:, 0].sum().backward()
    assert all(p.grad is None for p in model.classifier.parameters())
    for weight in (model.encoder.get_input_embeddings().weight, model.attention[-1].weight):
        assert weight.grad is not None and weight.grad.isfinite().all()
        assert weight.grad.abs().sum() > 0


@torch.no_grad()
def test_strict_standalone_checkpoint_compatibility():
    model = model_for("mean", "attention").eval()
    # The original GraphCodeBERT classifier inherited all parameters from the baseline.
    baseline = HierarchicalCodeBERTClassifier(
        encoder=RobertaModel(model.encoder_config, add_pooling_layer=False),
        chunk_pooling="mean", function_pooling="attention", dropout=0.0,
    )
    model.load_state_dict(baseline.state_dict(), strict=True)
    inputs, _ = batch_for([GRAPH, PLAIN], [GRAPH])
    chunks = model._encode_graph_chunks(inputs["input_ids"], inputs["position_idx"], inputs["attention_mask"])
    pooled = model._aggregate(chunks, inputs["function_index"], 2)
    expected = model.classifier(model.dropout(pooled)).squeeze(-1)
    torch.testing.assert_close(model(**inputs, batch_size=2), expected)
