"""Deterministic whole-graph batching for PyG.

    sampler = GraphBudgetBatchSampler(dataset, shuffle=True, seed=42)
    loader = torch_geometric.loader.DataLoader(dataset, batch_sampler=sampler)
    sampler.set_epoch(1)  # select another reproducible ordering
"""

from collections.abc import Iterator
from random import Random
from typing import Literal

from torch.utils.data import Sampler


class GraphBudgetBatchSampler(Sampler[list[int]]):
    """Greedily pack static graphs in dataset or seeded shuffle order.

    The defaults target a 6 GiB RTX 4050. With 773 float32 features the
    node inputs take at most 12.1 MiB. Model, activation and optimizer
    memory depend on the workload. Lower either limit for wider layers.

    Both limits are inclusive. The default rejects graphs exceeding either
    budget. Opting into 'singleton' explicitly permits an over-budget batch
    containing only that graph. No graphs are pruned or dropped here.
    """

    def __init__(
        self, dataset, *, max_nodes: int = 4096, max_edges: int = 16384,
        max_graphs: int | None = None, shuffle: bool = False, seed: int = 42,
        oversized: Literal["error", "singleton"] = "error",
        bucket_size: int | None = None,
    ):
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")
        if type(max_edges) is not int or max_edges < 0:
            raise ValueError("max_edges must be a nonnegative integer")
        if oversized not in ("error", "singleton"):
            raise ValueError("oversized must be 'error' or 'singleton'")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if max_graphs is not None and (type(max_graphs) is not int or max_graphs < 1):
            raise ValueError("max_graphs must be a positive integer")
        self.max_graphs = max_graphs
        if bucket_size is not None and (type(bucket_size) is not int or bucket_size < 1):
            raise ValueError("bucket_size must be a positive integer")
        self.bucket_size = bucket_size
        self.dataset = dataset
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.shuffle = shuffle
        self.seed = seed
        self.oversized = oversized
        self.epoch = 0
        self._sizes: dict[int, tuple[int, int]] = {}

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def _size(self, index: int) -> tuple[int, int]:
        if index not in self._sizes:
            if hasattr(self.dataset, "graph_size"):
                nodes, edges = self.dataset.graph_size(index)
            else:
                graph = self.dataset[index]
                nodes, edges = graph.num_nodes, graph.num_edges
            if type(nodes) is not int or nodes < 1 or type(edges) is not int or edges < 0:
                raise ValueError(f"invalid graph size at index {index}: {nodes} nodes, {edges} edges")
            self._sizes[index] = nodes, edges
        return self._sizes[index]

    def __iter__(self) -> Iterator[list[int]]:
        order = range(len(self.dataset))
        if self.shuffle or self.bucket_size:
            order = list(order)
        if self.shuffle:
            Random(self.seed + self.epoch).shuffle(order)
        if self.bucket_size:
            # Stable local sorting preserves the seeded update groups for hybrid batches.
            for start in range(0, len(order), self.bucket_size):
                stop = start + self.bucket_size
                order[start:stop] = sorted(order[start:stop], key=self.dataset.sequence_width)

        batch = []
        nodes = edges = 0
        for index in order:
            n, e = self._size(index)
            if n > self.max_nodes or e > self.max_edges:
                if self.oversized == "error":
                    raise ValueError(
                        f"graph at index {index} exceeds batch budget: "
                        f"{n} nodes (limit {self.max_nodes}), {e} edges (limit {self.max_edges})"
                    )
                if batch:
                    yield batch
                    batch = []
                    nodes = edges = 0
                yield [index]
                continue
            if batch and (len(batch) == self.max_graphs or nodes + n > self.max_nodes or edges + e > self.max_edges):
                yield batch
                batch = []
                nodes = edges = 0
            batch.append(index)
            nodes += n
            edges += e
        if batch:
            yield batch

    def __len__(self) -> int:
        # Recreate the local shuffle so a length query never advances it.
        return sum(1 for _ in self)
