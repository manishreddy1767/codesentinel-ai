"""Resumable, per-function FP16 cache for frozen GraphCodeBERT embeddings.

    cache = EmbeddingCache("artifacts/embeddings.sqlite3", encoder)
    for code, record in inputs:
        features = cache.encode(code, record)

Replay the same stream after interruption. Each successful call commits one
record. No source, labels or model weights are written to the cache.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import tokenizers
import torch
import transformers
from safetensors import SafetensorError
from safetensors.torch import load, save

from backend.ml import config
from backend.ml.graphs import GraphRecord

from .node_embeddings import FrozenGraphCodeBERT, NodeEmbeddings


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _tokenizer_hash(tokenizer):
    # The serialized fast tokenizer includes BPE merges, normalization,
    # pre-tokenization, added tokens, the vocabulary and post-processing.
    return _digest({
        "class": type(tokenizer).__qualname__,
        "backend": tokenizer.backend_tokenizer.to_str(),
        "special_tokens": tokenizer.special_tokens_map,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
    })


def _checksum(key, data):
    digest = hashlib.sha256(key.encode())
    digest.update(data)
    return digest.digest()


def _graph_hash(record):
    return _digest(record.graph.model_dump(mode="json", exclude={"label"}))


def _decode(payload, node_ids, semantic_dim):
    tensors = load(payload)
    values = tensors["embeddings"]
    counts = tensors["token_counts"]
    mask = tensors["truncated_mask"]
    flag = tensors["truncated"]
    n = len(node_ids)
    if (values.ndim != 2 or values.size(0) != n or not values.size(1)
            or (semantic_dim is not None and values.size(1) != semantic_dim) or values.dtype != torch.float16
            or counts.shape != (n,) or counts.dtype != torch.long or (counts < 0).any()
            or mask.shape != (n,) or mask.dtype != torch.bool
            or flag.ndim != 0 or flag.dtype != torch.bool
            or not values.isfinite().all() or values[counts == 0].count_nonzero()):
        raise ValueError("invalid cached node embeddings")
    return NodeEmbeddings(node_ids, values, counts, mask, flag.item())


class MissingEmbeddingError(KeyError):
    """No matching cached features exist for the requested graph."""


def read_cached_embeddings(
    path: str | Path, record: GraphRecord, *, fingerprint: str | None = None,
    semantic_dim: int | None = None,
) -> NodeEmbeddings:
    """Read one verified row without a live encoder or a writable connection.

    Supply the full fingerprint to pin a source and encoder configuration.
    Without it, only a unique entry for this split, ID and graph is accepted.
    """
    path = Path(path).resolve()
    identity = f"{record.split} function {record.function_id!r}"
    if not path.is_file():
        raise FileNotFoundError(f"missing embedding cache for {identity}: {path}")
    graph_hash = _graph_hash(record)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if fingerprint is None:
            candidates = db.execute("""
                SELECT fingerprint FROM node_embeddings
                WHERE json_extract(fingerprint, '$.graph') = ?
                  AND json_extract(fingerprint, '$.split') = ?
                  AND json_extract(fingerprint, '$.function_id') = ?
                LIMIT 2
            """, (graph_hash, record.split, record.function_id)).fetchall()
            if not candidates:
                raise MissingEmbeddingError(f"missing cached embeddings for {identity}")
            if len(candidates) > 1:
                raise ValueError(f"ambiguous cached embeddings for {identity}, supply a fingerprint")
            fingerprint = candidates[0][0]
        meta = json.loads(fingerprint)
        if (meta["split"], meta["function_id"], meta["graph"]) != (record.split, record.function_id, graph_hash):
            raise ValueError(f"cache fingerprint mismatch for {identity}")
        row = db.execute("SELECT checksum, payload FROM node_embeddings WHERE fingerprint = ?",
                         (fingerprint,)).fetchone()
    if row is None:
        raise MissingEmbeddingError(f"missing cached embeddings for {identity}")
    if not isinstance(row[1], bytes) or _checksum(fingerprint, row[1]) != row[0]:
        raise ValueError(f"embedding checksum mismatch for {identity}")
    try:
        return _decode(row[1], tuple(n.id for n in record.graph.nodes), semantic_dim)
    except (SafetensorError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid cached embeddings for {identity}") from exc


class EncoderFingerprint:
    """Compute frozen feature identities without opening a writable cache."""

    def __init__(self, encoder: FrozenGraphCodeBERT):
        self.encoder = encoder
        self._versions = None

    def _model_hash(self):
        model = self.encoder.encoder
        state = model.state_dict(keep_vars=True)
        # Hash actual weights once per frozen model. Reloads, device/dtype
        # changes and in-place updates invalidate the in-process shortcut.
        versions = tuple(
            (name, id(t), t.data_ptr(), t._version, t.dtype, t.shape, t.device)
            for name, t in state.items() if not t.is_inference()
        )
        # Inference tensors lack mutation counters, so never assume they
        # still contain the weights hashed on the previous call.
        if len(versions) != len(state) or self._versions != versions:
            digest = hashlib.sha256()
            for name, tensor in sorted(state.items()):
                digest.update(_json([name, str(tensor.dtype), list(tensor.shape)]).encode())
                # Stream one tensor at a time, including BF16 and scalar buffers.
                raw = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu()
                digest.update(memoryview(raw.numpy()))
            self._weights = digest.hexdigest()
            self._versions = versions
        return _digest({
            "class": type(model).__qualname__, "weights": self._weights,
            "config": model.config.to_dict(),
        })

    def fingerprint(
        self, code: str, record: GraphRecord, *, dfg: dict | None = None,
        max_length: int = config.MAX_LENGTH, overlap: int = config.CHUNK_OVERLAP,
        max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
    ) -> str:
        """Return the exact key for later read-only access, without running inference."""
        # Increment the format version for changes to alignment, pooling or storage.
        settings = {
            "format": 1, "pooling": "mean-visible", "dtype": "float16",
            "chunk_batch_size": self.encoder.chunk_batch_size, "device": str(self.encoder.device),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "dfg": dfg, "max_length": max_length,
            "overlap": overlap, "max_chunks": max_chunks,
        }
        return _json({
            "split": record.split, "function_id": record.function_id,
            "source": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "graph": _graph_hash(record),
            "model": self._model_hash(), "tokenizer": _tokenizer_hash(self.encoder.tokenizer),
            "configuration": _digest(settings),
        })


class EmbeddingCache(EncoderFingerprint):
    """One frozen encoder per cache handle. Safe to reopen across processes."""

    def __init__(self, path: str | Path, encoder: FrozenGraphCodeBERT):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(encoder)
        self.hits = self.misses = 0
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS node_embeddings (
                fingerprint TEXT PRIMARY KEY, checksum BLOB NOT NULL, payload BLOB NOT NULL
            ) WITHOUT ROWID""")
            db.execute("""CREATE INDEX IF NOT EXISTS embedding_graph_lookup ON node_embeddings (
                json_extract(fingerprint, '$.graph'), json_extract(fingerprint, '$.split'),
                json_extract(fingerprint, '$.function_id')
            )""")

    def encode(
        self, code: str, record: GraphRecord, *, dfg: dict | None = None,
        max_length: int = config.MAX_LENGTH, overlap: int = config.CHUNK_OVERLAP,
        max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
    ) -> NodeEmbeddings:
        """Return CPU FP16 vectors on both hits and misses. Rebuild corrupt rows."""
        options = dict(max_length=max_length, overlap=overlap, max_chunks=max_chunks, dfg=dfg)
        key = self.fingerprint(code, record, **options)
        semantic_dim = self.encoder.encoder.config.hidden_size
        node_ids = tuple(node.id for node in record.graph.nodes)
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT checksum, payload FROM node_embeddings WHERE fingerprint = ?", (key,)).fetchone()
            if row and isinstance(row[1], bytes) and row[0] == _checksum(key, row[1]):
                try:
                    result = _decode(row[1], node_ids, semantic_dim)
                except (SafetensorError, KeyError, ValueError):
                    pass
                else:
                    self.hits += 1
                    return result

            self.misses += 1
            result = self.encoder.encode(code, record.graph, **options)
            if result.node_ids != node_ids:
                raise ValueError("encoder output does not match graph node order")
            payload = save({
                "embeddings": result.embeddings.half().contiguous(),
                "token_counts": result.token_counts,
                "truncated_mask": result.truncated_mask,
                "truncated": torch.tensor(result.truncated, dtype=torch.bool),
            })
            # Validate before committing, including overflow from FP16 conversion.
            stored = _decode(payload, node_ids, semantic_dim)
            with db:
                db.execute("INSERT OR REPLACE INTO node_embeddings VALUES (?, ?, ?)",
                           (key, _checksum(key, payload), payload))
            return stored
