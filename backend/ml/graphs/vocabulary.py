"""Stable node type IDs fitted from training graphs only.

    vocab = NodeTypeVocabulary.from_shards("artifacts/graphs/train")
    vocab.save("artifacts/graphs/node_types.json")
    ids = NodeTypeVocabulary.load("artifacts/graphs/node_types.json").encode(graph)
"""

from collections.abc import Iterable
from functools import cached_property
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from .schema import FunctionGraph, GraphNode, GraphRecord, NodeType
from .shards import ShardedGraphDataset

TypeKey = tuple[NodeType, StrictStr]


class NodeTypeVocabulary(BaseModel):
    """Entry at position i has ID i + 1. Zero is reserved for unknown types."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1]
    split: Literal["train"]
    unknown_id: Literal[0]
    entries: tuple[TypeKey, ...] = Field(min_length=1)

    @field_validator("entries")
    @classmethod
    def validate_entries(cls, entries):
        if any(not name.strip() for _, name in entries):
            raise ValueError("blank node type")
        if entries != tuple(sorted(set(entries))):
            raise ValueError("node types must be unique and sorted")
        return entries

    @classmethod
    def fit(cls, records: Iterable[GraphRecord]) -> Self:
        """Stream training records once, independent of label, frequency and order."""
        keys = set()
        for record in records:
            if record.split != "train":
                raise ValueError(f"expected train record, found {record.split}")
            keys.update((node.graph_type, node.type) for node in record.graph.nodes)
        if not keys:
            raise ValueError("cannot fit a vocabulary without training graphs")
        return cls(version=1, split="train", unknown_id=0, entries=tuple(sorted(keys)))

    @classmethod
    def from_shards(cls, directory: str | Path) -> Self:
        return cls.fit(ShardedGraphDataset(directory, split="train"))

    @cached_property
    def _ids(self) -> dict[TypeKey, int]:
        return {key: i for i, key in enumerate(self.entries, start=1)}

    def __len__(self) -> int:
        return len(self.entries) + 1

    def lookup(self, node: GraphNode) -> int:
        return self._ids.get((node.graph_type, node.type), self.unknown_id)

    def encode(self, graph: FunctionGraph) -> tuple[int, ...]:
        """Return IDs in graph.nodes order without fitting on inference data."""
        return tuple(self.lookup(node) for node in graph.nodes)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((self.model_dump_json(indent=2) + "\n").encode("utf-8"))

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_bytes())
