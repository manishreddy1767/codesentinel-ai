"""Lazy function records and dynamically padded GraphCodeBERT batches."""

import json
from array import array
from functools import cached_property, partial
from pathlib import Path

import torch
from torch.utils.data import Dataset

from backend.ml import config
from backend.ml.embeddings.graphcodebert import DFGAlignment, build_graph_inputs
from backend.ml.embeddings.graphcodebert_chunking import chunk_graph_function
from backend.ml.graphs.schema import Split


class GraphCodeBERTDataset(Dataset):
    """Index nonblank JSONL rows without retaining code, tokens or dense masks.

    Each row has a binary target and either a list of serialized DFGAlignment
    objects in chunks, or func and dfg for on-demand chunking with a supplied
    tokenizer. An optional function-level truncated flag survives both paths.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer=None,
        *,
        max_length: int = config.MAX_LENGTH,
        overlap: int = config.CHUNK_OVERLAP,
        max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
        split: Split | None = None,
    ):
        if not 3 <= max_length <= 512 or overlap < 0 or max_chunks < 1:
            raise ValueError("invalid GraphCodeBERT chunk limits")
        self.path = Path(path).resolve()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap = overlap
        self.max_chunks = max_chunks
        self.split = split
        self._offsets = array("Q")
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                if line.strip():
                    self._offsets.append(offset)
                offset += len(line)
        if not self._offsets:
            raise ValueError(f"{self.path} contained no records")

    def __len__(self):
        return len(self._offsets)

    def _identity(self, row):
        """Retain source IDs for fusion without requiring IDs for standalone classification."""
        if "idx" in row and "function_id" in row:
            if type(row["idx"]) is not type(row["function_id"]) or row["idx"] != row["function_id"]:
                raise ValueError("conflicting idx and function_id")
        identity = {}
        if "function_id" in row or "idx" in row:
            identity["function_id"] = row.get("function_id", row.get("idx"))
        if self.split is not None or "split" in row:
            if self.split is not None and row.get("split", self.split) != self.split:
                raise ValueError(f"split mismatch for function {identity.get('function_id')!r}")
            identity["split"] = row.get("split", self.split)
        return identity

    def iter_identities(self):
        """Read join metadata in dataset order without tokenizing or building attention masks."""
        with self.path.open("rb") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    yield {**self._identity(row), "target": row.get("target")}

    @cached_property
    def _metadata(self):
        """Scan labels only when requested, without building any graphs or masks."""
        targets, counts, widths = [], [], []
        with self.path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("target") not in (0, 1):
                    raise ValueError(f"invalid binary target at index {len(targets)}")
                targets.append(row["target"])
                if "chunks" in row:
                    if not row["chunks"] or not isinstance(row["chunks"][0], dict):
                        raise ValueError("expected GraphCodeBERT chunks with DFG mappings")
                    counts.append(min(len(row["chunks"]), self.max_chunks))
                    widths.append(max(
                        len(c["input_ids"]) + len(c.get("node_ids", []))
                        for c in row["chunks"][:self.max_chunks]
                    ))
                elif "func" in row and "dfg" in row and self.tokenizer is not None:
                    counts.append(None)
                    widths.append(None)
                else:
                    raise ValueError("expected graph chunks or func and dfg with a tokenizer")
        return targets, counts, widths

    def sequence_width(self, index):
        width = self._metadata[2][index]
        if width is None:
            raise ValueError("length bucketing requires precomputed chunks")
        return width

    @property
    def targets(self):
        return self._metadata[0]

    @property
    def chunk_counts(self):
        return self._metadata[1]

    def class_counts(self):
        positives = sum(self.targets)
        return len(self) - positives, positives

    def pos_weight(self, cap=None):
        negatives, positives = self.class_counts()
        if not positives or not negatives:
            return 1.0
        return min(negatives / positives, config.MAX_POS_WEIGHT if cap is None else cap)

    def total_chunks(self):
        return None if None in self.chunk_counts else sum(self.chunk_counts)

    def __getitem__(self, index: int) -> dict:
        # No shared file cursor across DataLoader workers.
        with self.path.open("rb") as stream:
            stream.seek(self._offsets[index])
            row = json.loads(stream.readline())
        if row.get("target") not in (0, 1):
            raise ValueError(f"invalid binary target at index {index}")

        if "chunks" in row:
            if not row["chunks"]:
                raise ValueError(f"function at index {index} has zero chunks")
            truncated = len(row["chunks"]) > self.max_chunks
            chunks = []
            for entry in row["chunks"][:self.max_chunks]:
                chunk = DFGAlignment(
                    input_ids=entry["input_ids"],
                    node_ids=entry["node_ids"],
                    dfg_to_code=[tuple(span) for span in entry["dfg_to_code"]],
                    dfg_to_dfg=entry["dfg_to_dfg"],
                )
                if len(chunk.input_ids) + len(chunk.node_ids) > self.max_length:
                    raise ValueError("stored graph chunk exceeds max_length; rechunk before batching")
                chunks.append(chunk)
        else:
            if self.tokenizer is None or "func" not in row or "dfg" not in row:
                raise ValueError("on-demand chunking requires func, dfg and a tokenizer")
            chunks, truncated = chunk_graph_function(
                row["func"], row["dfg"], self.tokenizer,
                max_length=self.max_length, overlap=self.overlap, max_chunks=self.max_chunks,
            )
        return {
            **self._identity(row),
            "index": index,
            "target": row["target"],
            "chunks": chunks,
            "truncated": truncated or bool(row.get("truncated", False)),
        }


def collate_graphcodebert(batch, *, tokenizer, max_length: int = config.MAX_LENGTH) -> dict:
    """Flatten functions to N chunks. DFG indices remain local to each chunk.

    Token and position tensors are [N,L], boolean visibility is [N,L,L].
    Only the longest active sequence determines L. No padding nodes or
    dependencies are added to the ragged mappings.
    """
    if not batch or any(not item["chunks"] for item in batch):
        raise ValueError("expected a nonempty batch with at least one chunk per function")
    chunks = [chunk for item in batch for chunk in item["chunks"]]
    width = max(len(chunk.input_ids) + len(chunk.node_ids) for chunk in chunks)
    if width > max_length or max_length > 512:
        raise ValueError("graph chunk exceeds context limit")
    ids = torch.empty((len(chunks), width), dtype=torch.long)
    positions = torch.empty_like(ids)
    masks = torch.empty((len(chunks), width, width), dtype=torch.bool)
    for i, chunk in enumerate(chunks):
        graph = build_graph_inputs(chunk, tokenizer, max_length=width, pad_to_max_length=True)
        ids[i] = graph.input_ids
        positions[i] = graph.position_idx
        masks[i] = graph.attention_mask

    counts = torch.tensor([len(item["chunks"]) for item in batch], dtype=torch.long)
    return {
        "input_ids": ids,
        "position_idx": positions,
        "attention_mask": masks,
        "node_ids": [chunk.node_ids for chunk in chunks],
        "dfg_to_code": [chunk.dfg_to_code for chunk in chunks],
        "dfg_to_dfg": [chunk.dfg_to_dfg for chunk in chunks],
        "function_index": torch.arange(len(batch)).repeat_interleave(counts),
        "num_chunks": counts,
        "targets": torch.tensor([item["target"] for item in batch], dtype=torch.float32),
        "truncated": torch.tensor([item.get("truncated", False) for item in batch], dtype=torch.bool),
    }


def make_graphcodebert_collate_fn(tokenizer, max_length: int = config.MAX_LENGTH):
    """Return a picklable collator for torch.utils.data.DataLoader."""
    return partial(collate_graphcodebert, tokenizer=tokenizer, max_length=max_length)
