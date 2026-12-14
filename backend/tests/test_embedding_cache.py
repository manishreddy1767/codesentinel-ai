"""Offline synthetic checks for FP16 cache persistence and invalidation."""

import copy
import sqlite3
from contextlib import closing

import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from backend.ml.embeddings.embedding_cache import EmbeddingCache
from backend.ml.embeddings.node_embeddings import FrozenGraphCodeBERT
from backend.ml.graphs import GraphRecord
from backend.ml.graphs.extraction import extract_function

CODE = "int f(int x){return x + 1;}"


@pytest.fixture
def encoder():
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", *sorted(ByteLevel.alphabet())]
    tokenizer = RobertaTokenizerFast(vocab={t: i for i, t in enumerate(tokens)}, merges=[])
    cfg = RobertaConfig(vocab_size=len(tokens), hidden_size=8, intermediate_size=16,
                        num_attention_heads=2, num_hidden_layers=1)
    return FrozenGraphCodeBERT(RobertaModel(cfg, add_pooling_layer=False), tokenizer, device="cpu")


@pytest.fixture
def record():
    graph = extract_function(CODE, "c", 0, coarsen=True).graph
    return GraphRecord(function_id="007", split="train", graph=graph)


def test_round_trip_fp16_masks_and_no_reencoding(tmp_path, encoder, record, monkeypatch):
    path = tmp_path / "nested" / "cache.db"
    options = dict(max_length=10, max_chunks=1)
    expected = encoder.encode(CODE, record.graph, **options)
    first = EmbeddingCache(path, encoder).encode(CODE, record, **options)
    monkeypatch.setattr(encoder, "encode", lambda *a, **kw: pytest.fail("unexpected inference"))
    reopened = EmbeddingCache(path, encoder)
    second = reopened.encode(CODE, record, **options)
    assert (reopened.hits, reopened.misses) == (1, 0)
    for result in (first, second):
        assert result.embeddings.device.type == "cpu" and result.embeddings.dtype == torch.float16
        assert torch.equal(result.embeddings, expected.embeddings.half())
        assert result.node_ids == expected.node_ids
        assert torch.equal(result.token_counts, expected.token_counts)
        assert torch.equal(result.truncated_mask, expected.truncated_mask)
        assert torch.equal(result.matched, expected.matched)
        assert result.truncated and not result.embeddings[~result.matched].count_nonzero()


def test_fingerprint_invalidation(tmp_path, encoder, record):
    cache = EmbeddingCache(tmp_path / "cache.db", encoder)
    cache.encode(CODE, record)
    cache.encode(CODE, record)
    assert (cache.hits, cache.misses) == (1, 1)
    cache.encode(CODE.replace("1", "2"), record)
    cache.encode(CODE, record, overlap=7)
    cache.encode(CODE, record, max_chunks=1)
    cache.encode(CODE, record, max_length=64)
    cache.encode(CODE, record, dfg={"nodes": [], "edges": []})
    cache.encode(CODE, record.model_copy(update={"split": "test"}))
    cache.encode(CODE, record.model_copy(update={"function_id": 7}))
    for change in ({"nodes": record.graph.nodes[::-1]}, {"edges": ()}):
        graph = record.graph.model_copy(update=change)
        cache.encode(CODE, record.model_copy(update={"graph": graph}))
    assert (cache.hits, cache.misses) == (1, 10)
    encoder.chunk_batch_size = 1
    cache.encode(CODE, record)
    encoder.tokenizer.add_tokens(["unused_token"])
    cache.encode(CODE, record)
    with torch.no_grad():
        next(encoder.encoder.parameters()).add_(0.01)
    cache.encode(CODE, record)
    encoder.encoder.config.layer_norm_eps *= 2
    cache.encode(CODE, record)
    assert (cache.hits, cache.misses) == (1, 14)


def test_resume_after_interruption(tmp_path, encoder, record, monkeypatch):
    path = tmp_path / "cache.db"
    other = record.model_copy(update={"function_id": "next"})
    cache = EmbeddingCache(path, encoder)
    cache.encode(CODE, record)

    def interrupted(*args, **kwargs):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(encoder, "encode", interrupted)
        with pytest.raises(InterruptedError):
            cache.encode(CODE, other)
    resumed = EmbeddingCache(path, encoder)
    for item in (record, other):
        resumed.encode(CODE, item)
    assert (resumed.hits, resumed.misses) == (1, 1)


def test_corrupt_payload_rebuilt_then_reused(tmp_path, encoder, record):
    cache = EmbeddingCache(tmp_path / "cache.db", encoder)
    expected = cache.encode(CODE, record)
    with closing(sqlite3.connect(cache.path)) as db, db:
        db.execute("UPDATE node_embeddings SET payload = ?", (b"corrupt",))
    for _ in range(2):
        assert torch.equal(cache.encode(CODE, record).embeddings, expected.embeddings)
    assert (cache.hits, cache.misses) == (1, 2)


def test_reloaded_model_uses_weight_contents_not_object_identity(tmp_path, encoder, record):
    path = tmp_path / "cache.db"
    EmbeddingCache(path, encoder).encode(CODE, record)
    clone = copy.deepcopy(encoder)
    reopened = EmbeddingCache(path, clone)
    reopened.encode(CODE, record)
    assert reopened.hits == 1
    with torch.no_grad():
        next(clone.encoder.parameters()).zero_()
    changed = EmbeddingCache(path, clone)
    changed.encode(CODE, record)
    assert changed.misses == 1


def test_fp16_overflow_never_committed(tmp_path, encoder, record, monkeypatch):
    cache = EmbeddingCache(tmp_path / "cache.db", encoder)
    invalid = encoder.encode(CODE, record.graph)
    invalid.embeddings[0, 0] = 100_000.0
    monkeypatch.setattr(encoder, "encode", lambda *a, **kw: invalid)
    with pytest.raises(ValueError, match="invalid cached"):
        cache.encode(CODE, record)
    with closing(sqlite3.connect(cache.path)) as db:
        assert db.execute("SELECT count(*) FROM node_embeddings").fetchone() == (0,)
