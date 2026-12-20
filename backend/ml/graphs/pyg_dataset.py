"""Lazy PyG access to a single split of sharded graphs and cached embeddings.

    dataset = LazyPyGDataset("artifacts/graphs/train", "artifacts/cache.db",
                             vocabulary, split="train", semantic_dim=768)
    from backend.ml.graphs.batching import GraphBudgetBatchSampler
    loader = torch_geometric.loader.DataLoader(dataset, batch_sampler=GraphBudgetBatchSampler(dataset))
"""

from collections.abc import Mapping
from pathlib import Path

from torch_geometric.data import Dataset

from backend.ml.models.gnn_config import GNNConfig

from .features import NodeFeatures
from .pyg import FunctionData, to_pyg_data
from .schema import FunctionId, GraphRecord, Split
from .shards import ShardedGraphDataset
from .vocabulary import NodeTypeVocabulary


class LazyPyGDataset(Dataset):
    """Keep only metadata in memory and open files within the requesting worker.

    Provide fingerprints keyed by typed function ID to select a specific
    cache version. A supplied mapping must cover every requested function.
    Missing entries never change dataset length or trigger inference.
    """

    def __init__(
        self, graph_dir: str | Path, cache_path: str | Path | None, vocabulary: NodeTypeVocabulary,
        *, split: Split, add_reverse: bool = False, semantic_dim: int | None = None,
        fingerprints: Mapping[FunctionId, str] | None = None,
    ):
        super().__init__()
        if cache_path is None and semantic_dim != 0:
            raise ValueError("combined features require a cache_path")
        if semantic_dim == 0 and fingerprints is not None:
            raise ValueError("structural_only does not use embedding fingerprints")
        self.graphs = ShardedGraphDataset(graph_dir, split=split)
        self.split = self.graphs.split
        self.cache_path = Path(cache_path).resolve() if cache_path is not None and semantic_dim != 0 else None
        self.vocabulary = vocabulary
        self.add_reverse = add_reverse
        self.semantic_dim = semantic_dim
        self.fingerprints = fingerprints

    @classmethod
    def from_config(
        cls, graph_dir: str | Path, vocabulary: NodeTypeVocabulary, config: GNNConfig,
        *, split: Split, cache_path: str | Path | None = None, add_reverse: bool = False,
        fingerprints: Mapping[FunctionId, str] | None = None,
    ):
        """Use the same shards and edge policy for either GNN feature mode."""
        semantic_dim = config.input_dim - len(NodeFeatures._fields)
        config.validate_graph_schema(semantic_dim=semantic_dim, add_reverse=add_reverse)
        return cls(graph_dir, cache_path, vocabulary, split=split, add_reverse=add_reverse,
                   semantic_dim=semantic_dim, fingerprints=fingerprints)

    def len(self) -> int:
        return len(self.graphs)

    def graph_record(self, index: int) -> GraphRecord:
        """Read a graph in subset order without opening the embedding cache."""
        return self.graphs[self.indices()[index]]

    def graph_size(self, index: int) -> tuple[int, int]:
        """Count the edges PyG will receive without opening the embedding cache."""
        graph = self.graph_record(index).graph
        return len(graph.nodes), len(graph.edges) * (2 if self.add_reverse else 1)

    def get(self, idx: int) -> FunctionData:
        record = self.graphs[idx]
        if self.semantic_dim == 0:
            return to_pyg_data(record, None, self.vocabulary, add_reverse=self.add_reverse, semantic_dim=0)

        from backend.ml.embeddings.embedding_cache import MissingEmbeddingError, read_cached_embeddings

        key = None
        if self.fingerprints is not None:
            key = self.fingerprints.get(record.function_id)
            if key is None:
                raise MissingEmbeddingError(f"missing fingerprint for {self.split} function {record.function_id!r}")
        embeddings = read_cached_embeddings(
            self.cache_path, record, fingerprint=key, semantic_dim=self.semantic_dim,
        )
        return to_pyg_data(record, embeddings, self.vocabulary,
                           add_reverse=self.add_reverse, semantic_dim=self.semantic_dim)
