"""Offline round trips from synthetic C functions through SQLite and PyG."""

import pickle
import sqlite3
from contextlib import closing

import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from torch_geometric.loader import DataLoader
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from backend.ml.embeddings.embedding_cache import EmbeddingCache, MissingEmbeddingError
from backend.ml.embeddings.node_embeddings import FrozenGraphCodeBERT
from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards
from backend.ml.graphs.extraction import extract_function
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.models.gnn_config import GNNConfig


@pytest.fixture
def store(tmp_path):
    codes = ["int f(int x){return x;}", "int g(int x){x++;return x;}"]
    records = [
        GraphRecord(function_id=key, split="train", graph=extract_function(code, "c", i, coarsen=True).graph)
        for i, (key, code) in enumerate(zip((7, "7"), codes, strict=False))
    ]
    folder = tmp_path / "train"
    write_graph_shards(records, folder, split="train", shard_size=1)
    args = (folder, tmp_path / "cache.db", NodeTypeVocabulary.fit(records))
    return args, codes, records


@pytest.fixture
def cache(store):
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", *sorted(ByteLevel.alphabet())]
    tokenizer = RobertaTokenizerFast(vocab={t: i for i, t in enumerate(tokens)}, merges=[])
    cfg = RobertaConfig(vocab_size=len(tokens), hidden_size=8, intermediate_size=16,
                        num_attention_heads=2, num_hidden_layers=1)
    encoder = FrozenGraphCodeBERT(RobertaModel(cfg, add_pooling_layer=False), tokenizer, device="cpu")
    return EmbeddingCache(store[0][1], encoder)


@pytest.mark.parametrize("workers", [0, 1])
def test_lazy_batching_across_shards_preserves_identity(store, cache, workers):
    args, codes, records = store
    dataset = LazyPyGDataset(*args, split="train", add_reverse=True, semantic_dim=8)
    assert len(dataset) == 2
    expected = [cache.encode(c, r) for c, r in zip(codes, records, strict=False)]
    dataset = pickle.loads(pickle.dumps(dataset))
    batch, = DataLoader(dataset, batch_size=2, num_workers=workers)
    assert batch.validate()
    assert batch.function_id == [7, "7"] and batch.split == ["train", "train"]
    assert batch.y.tolist() == [0, 1]
    assert batch.num_edges == 2 * sum(len(r.graph.edges) for r in records)
    src, dst = batch.edge_index
    assert torch.equal(batch.batch[src], batch.batch[dst])
    for item, emb in zip(batch.to_data_list(), expected, strict=True):
        assert item.x.size(1) == 13
        assert torch.equal(item.x[:, :8], emb.embeddings.float())
        assert torch.equal(item.matched, emb.matched)
    assert dataset[-1].function_id == "7"
    assert dataset[[1, 0]][1].function_id == 7
    with pytest.raises(IndexError):
        dataset[2]


def test_missing_database_is_not_created(store):
    args, _, _ = store
    dataset = LazyPyGDataset(*args, split="train")
    with pytest.raises(FileNotFoundError, match="train function 7"):
        dataset[0]
    assert not args[1].exists()


def test_ablation_only_removes_semantic_columns(store, cache):
    (folder, path, vocab), codes, records = store
    for code, record in zip(codes, records, strict=False):
        cache.encode(code, record)
    baseline = GNNConfig(input_dim=13, pooling="attention")
    both = LazyPyGDataset.from_config(folder, vocab, baseline, split="train", cache_path=path, add_reverse=True)
    structural = LazyPyGDataset.from_config(folder, vocab, baseline.as_structural_only(),
                                             split="train", add_reverse=True)
    a, = DataLoader(both, batch_size=2)
    b, = DataLoader(structural, batch_size=2)
    assert torch.equal(b.x, a.x[:, 8:]) and b.x.size(1) == 5
    assert a.function_id == b.function_id and a.split == b.split
    for field in ("edge_index", "edge_type", "y", "batch", "ptr"):
        assert torch.equal(a[field], b[field])
    assert not b.matched.any() and not b.truncated_mask.any()


def test_only_requested_shard_and_cache_row_are_needed(store, cache):
    args, codes, records = store
    cache.encode(codes[1], records[1])
    dataset = LazyPyGDataset(*args, split="train")
    with pytest.raises(MissingEmbeddingError, match="train function 7"):
        dataset[0]
    (args[0] / "graph-shard-000000.idx").write_bytes(b"")
    assert dataset[1].function_id == "7" and len(dataset) == 2
    with pytest.raises(ValueError, match="truncated graph index"):
        dataset[0]


def test_split_and_graph_mismatch_never_reuse_embeddings(store, cache):
    args, codes, records = store
    with pytest.raises(ValueError, match="requested valid"):
        LazyPyGDataset(*args, split="valid")
    cache.encode(codes[0], records[0].model_copy(update={"split": "test"}))
    cache.encode(codes[1], records[1].model_copy(update={"function_id": 7}))
    dataset = LazyPyGDataset(*args, split="train")
    with pytest.raises(MissingEmbeddingError):
        dataset[0]


def test_ambiguous_version_requires_matching_fingerprint(store, cache):
    args, codes, records = store
    first = cache.encode(codes[0], records[0])
    key = cache.fingerprint(codes[0], records[0])
    cache.encode(codes[0], records[0], max_length=8, max_chunks=1)
    with pytest.raises(ValueError, match="ambiguous"):
        LazyPyGDataset(*args, split="train")[0]
    dataset = LazyPyGDataset(*args, split="train", fingerprints={7: key})
    assert torch.equal(dataset[0].x[:, :8], first.embeddings.float())
    with pytest.raises(MissingEmbeddingError, match="missing fingerprint"):
        dataset[1]
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        LazyPyGDataset(*args, split="train", fingerprints={"7": key})[1]


def test_corruption_and_wrong_dimensions_fail_without_recomputing(store, cache):
    args, codes, records = store
    cache.encode(codes[0], records[0])
    with pytest.raises(ValueError, match="invalid cached embeddings"):
        LazyPyGDataset(*args, split="train", semantic_dim=9)[0]
    with closing(sqlite3.connect(cache.path)) as db, db:
        db.execute("UPDATE node_embeddings SET payload = ?", (b"corrupt",))
    with pytest.raises(ValueError, match="checksum mismatch"):
        LazyPyGDataset(*args, split="train")[0]
