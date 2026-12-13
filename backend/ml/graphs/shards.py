"""Stream labelled CPGs to split-specific shards and read one function at a time.

    write_graph_shards(records, "artifacts/graphs/train", split="train")
    dataset = ShardedGraphDataset("artifacts/graphs/train", split="train")
    record = dataset[0]

Records may be GraphRecord objects or dictionaries from extraction's graphs.jsonl.
The index stores a byte offset, length and CRC32 per UTF-8 JSON line. File names
are derived from shard numbers, never from source IDs or manifest paths.
"""

from collections.abc import Iterable, Mapping
from itertools import chain, islice
from pathlib import Path
from struct import Struct
from typing import Literal
from zlib import crc32

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StrictInt, StrictStr

from .pruning import PruningReport
from .schema import FunctionGraph

Split = Literal["train", "valid", "test"]
_INDEX = Struct("<QQI")
_MANIFEST = "graph-manifest.json"


class GraphRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    function_id: StrictInt | StrictStr = Field(validation_alias=AliasChoices("function_id", "idx"))
    split: Split
    graph: FunctionGraph
    language: str | None = None
    line: int | None = Field(default=None, ge=1)
    pruning: PruningReport | None = None


class _Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1]
    split: Split
    shard_size: int = Field(gt=0)
    count: int = Field(ge=0)


def write_graph_shards(
    records: Iterable[GraphRecord | Mapping],
    out_dir: str | Path,
    *,
    split: Split,
    shard_size: int = 1024,
) -> int:
    """Write in input order to a new directory. Only completed stores get a manifest."""
    manifest = _Manifest(version=1, split=split, shard_size=shard_size, count=0)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=False)
    rows = iter(records)
    count = 0
    seen = set()
    for first in rows:
        stem = directory / f"graph-shard-{count // shard_size:06d}"
        with stem.with_suffix(".jsonl").open("xb") as data, stem.with_suffix(".idx").open("xb") as index:
            for raw in chain((first,), islice(rows, shard_size - 1)):
                if isinstance(raw, GraphRecord):
                    record = raw
                elif isinstance(raw, Mapping):
                    record = GraphRecord.model_validate({"split": split, **raw})
                else:
                    raise ValueError(f"invalid graph record at index {count}")
                if record.split != split:
                    raise ValueError(f"function {record.function_id!r} belongs to {record.split}, expected {split}")
                if record.function_id in seen:
                    raise ValueError(f"duplicate function ID {record.function_id!r} in {split}")
                seen.add(record.function_id)
                payload = record.model_dump_json().encode("utf-8") + b"\n"
                index.write(_INDEX.pack(data.tell(), len(payload), crc32(payload)))
                data.write(payload)
                count += 1

    temp = directory / (_MANIFEST + ".tmp")
    temp.write_text(manifest.model_copy(update={"count": count}).model_dump_json(), encoding="utf-8")
    temp.replace(directory / _MANIFEST)
    return count


class ShardedGraphDataset:
    """Map-style dataset. No shared cursors or shard contents in worker memory."""

    def __init__(self, directory: str | Path, *, split: Split | None = None):
        self.directory = Path(directory).resolve()
        self.manifest = _Manifest.model_validate_json((self.directory / _MANIFEST).read_bytes())
        self.split = self.manifest.split
        if split is not None and split != self.split:
            raise ValueError(f"requested {split}, found {self.split}")

    def __len__(self) -> int:
        return self.manifest.count

    def __getitem__(self, index: int) -> GraphRecord:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard, slot = divmod(index, self.manifest.shard_size)
        stem = self.directory / f"graph-shard-{shard:06d}"
        with stem.with_suffix(".idx").open("rb") as offsets:
            offsets.seek(slot * _INDEX.size)
            entry = offsets.read(_INDEX.size)
        if len(entry) != _INDEX.size:
            raise ValueError(f"truncated graph index for record {index}")
        offset, size, checksum = _INDEX.unpack(entry)
        with stem.with_suffix(".jsonl").open("rb") as data:
            if not size or offset + size > data.seek(0, 2):
                raise ValueError(f"invalid graph extent for record {index}")
            data.seek(offset)
            payload = data.read(size)
        if crc32(payload) != checksum:
            raise ValueError(f"graph checksum mismatch for record {index}")
        record = GraphRecord.model_validate_json(payload)
        if record.split != self.split:
            raise ValueError(f"split mismatch for record {index}")
        return record
