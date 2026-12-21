"""Pair GraphCodeBERT chunks with PyG functions by source ID.

    pairs = HybridDataset(inputs, graphs)
    sampler = GraphBudgetBatchSampler(pairs, shuffle=True, seed=42)
    loader = torch.utils.data.DataLoader(
        pairs, batch_sampler=sampler, collate_fn=make_hybrid_collate_fn(tokenizer))

Use the torch DataLoader so the custom collator handles both modalities.
"""

from collections.abc import Sequence
from functools import partial
from typing import Literal, NamedTuple

from pydantic import TypeAdapter
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from backend.ml import config
from backend.ml.graphs.pyg import FunctionData
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.graphs.schema import FunctionId, Split

from .graphcodebert_dataset import GraphCodeBERTDataset, collate_graphcodebert

_ID = TypeAdapter(FunctionId)
_SPLIT = TypeAdapter(Split)


class _Identity(NamedTuple):
    function_id: FunctionId
    split: Split
    label: int


def _identity(function_id, split, label):
    if type(label) is not int or label not in (0, 1):
        raise ValueError(f"invalid binary label for function {function_id!r}")
    if function_id is None or split is None:
        raise ValueError("hybrid alignment requires function_id or idx and an explicit split")
    return _Identity(_ID.validate_python(function_id), _SPLIT.validate_python(split), label)


def _input_identity(item):
    return _identity(item.get("function_id"), item.get("split"), item.get("target"))


def _graph_identity(graph):
    if graph.y is None or graph.y.numel() != 1:
        raise ValueError("expected one graph label per function")
    return _identity(getattr(graph, "function_id", None), getattr(graph, "split", None), graph.y.item())


def _check_pair(expected, actual):
    if expected.function_id != actual.function_id:
        raise ValueError(f"function ID mismatch: {expected.function_id!r} vs {actual.function_id!r}")
    if expected.split != actual.split:
        raise ValueError(f"split mismatch for function {expected.function_id!r}")
    if expected.label != actual.label:
        raise ValueError(f"label mismatch for function {expected.function_id!r}")


class HybridDataset(Dataset):
    """Join in input order, retaining only indices, identities and graph sizes.

    Extra graphs are allowed for input subsets. Missing graphs raise unless
    explicitly skipped. A missing embedding is never treated as a missing graph.
    """

    def __init__(
        self, inputs: GraphCodeBERTDataset, graphs: LazyPyGDataset | Sequence[Data],
        *, missing_graph: Literal["error", "skip"] = "error",
    ):
        if missing_graph not in ("error", "skip"):
            raise ValueError("missing_graph must be 'error' or 'skip'")
        self.inputs = inputs
        self.graphs = graphs
        self.split = graphs.split if isinstance(graphs, LazyPyGDataset) else None
        by_id = {}
        for i in range(len(graphs)):
            if isinstance(graphs, LazyPyGDataset):
                record = graphs.graph_record(i)
                key = _Identity(record.function_id, record.split, int(record.graph.label))
                size = (len(record.graph.nodes), len(record.graph.edges) * (2 if graphs.add_reverse else 1))
            else:
                graph = graphs[i]
                key = _graph_identity(graph)
                size = (graph.num_nodes, graph.num_edges)
            if self.split is None:
                self.split = key.split
            if key.split != self.split:
                raise ValueError(f"graph split mismatch for function {key.function_id!r}")
            if key.function_id in by_id:
                raise ValueError(f"duplicate graph function ID {key.function_id!r}")
            by_id[key.function_id] = (i, key, size)

        self._pairs = []
        seen = set()
        missing = []
        for i, item in enumerate(inputs.iter_identities()):
            key = _input_identity(item)
            if self.split is None:
                self.split = key.split
            if key.split != self.split:
                raise ValueError(f"input split mismatch for function {key.function_id!r}")
            if key.function_id in seen:
                raise ValueError(f"duplicate input function ID {key.function_id!r}")
            seen.add(key.function_id)
            if key.function_id not in by_id:
                if missing_graph == "error":
                    raise ValueError(f"missing graph for {key.split} function {key.function_id!r}")
                missing.append(key.function_id)
                continue
            graph_index, actual, size = by_id[key.function_id]
            _check_pair(key, actual)
            self._pairs.append((i, graph_index, key, size))
        self.missing_graph_ids = tuple(missing)
        if not self._pairs:
            raise ValueError("no aligned functions")

    def __len__(self):
        return len(self._pairs)

    def training_metadata(self):
        counts = self.inputs.chunk_counts
        for i, _, key, size in self._pairs:
            yield key.function_id, key.label, counts[i], size

    def graph_size(self, index):
        return self._pairs[index][3]

    def sequence_width(self, index):
        return self.inputs.sequence_width(self._pairs[index][0])

    def __getitem__(self, index):
        input_index, graph_index, expected, _ = self._pairs[index]
        item = self.inputs[input_index]
        graph = self.graphs[graph_index]
        _check_pair(expected, _input_identity(item))
        _check_pair(expected, _graph_identity(graph))
        return item, graph


def collate_hybrid(batch, *, tokenizer, max_length: int = config.MAX_LENGTH):
    """Chunk owner i, graph i, target i and function_ids[i] describe the same function."""
    if not batch:
        raise ValueError("expected a nonempty hybrid batch")
    inputs, graphs = zip(*batch, strict=False)
    keys = [_input_identity(item) for item in inputs]
    for key, graph in zip(keys, graphs, strict=False):
        _check_pair(key, _graph_identity(graph))
        if key.split != keys[0].split:
            raise ValueError("mixed splits in hybrid batch")
    result = collate_graphcodebert(inputs, tokenizer=tokenizer, max_length=max_length)
    # FunctionData preserves mixed integer/string IDs through PyG collation.
    data = [g if isinstance(g, FunctionData) else FunctionData(**g.to_dict()) for g in graphs]
    result.update(graphs=Batch.from_data_list(data),
                  function_ids=[k.function_id for k in keys], split=keys[0].split)
    return result


def make_hybrid_collate_fn(tokenizer, max_length: int = config.MAX_LENGTH):
    return partial(collate_hybrid, tokenizer=tokenizer, max_length=max_length)
