"""Stream labelled CPGs to split-specific shards and read one function at a time.

    write_graph_shards(records, "artifacts/graphs/train", split="train")
    dataset = ShardedGraphDataset("artifacts/graphs/train", split="train")
    record = dataset[0]

Records may be GraphRecord objects or dictionaries from extraction's graphs.jsonl.
The index stores a byte offset, length and CRC32 per UTF-8 JSON line. File names
are derived from shard numbers, never from source IDs or manifest paths.

Use sibling train, valid and test directories under one dataset root for
cross-split function ID checks. Other paths are independent stores. Only
one writer may target a directory at a time. On interruption, resume with
the original input and options. The last unfinished shard is rebuilt.
"""

import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, closing
from pathlib import Path
from struct import Struct
from typing import Literal
from zlib import crc32

from pydantic import BaseModel, ConfigDict, Field

from .schema import GraphRecord, Split

_INDEX = Struct("<QQI")
_MANIFEST = "graph-manifest.json"


class _Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1]
    split: Split
    shard_size: int = Field(gt=0)
    count: int = Field(ge=0)


class _Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    manifest: _Manifest
    options: dict
    sealed: bool = False
    line: int = Field(default=0, ge=0)
    offset: int = Field(default=0, ge=0)
    failure_bytes: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    truncated: int = Field(default=0, ge=0)


def _publish(path, model):
    temp = path.with_suffix(".tmp")
    temp.write_text(model.model_dump_json(), encoding="utf-8")
    temp.replace(path)


def _publish_split(directory, manifest, ids):
    """Sibling train/valid/test directories form one dataset namespace."""
    if directory.name not in {"train", "valid", "test"}:
        _publish(directory / _MANIFEST, manifest)
        return
    # Serialize publication across splits. JSON keys distinguish 7 from "7".
    with closing(sqlite3.connect(directory.parent / "graph-splits.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS owners (id TEXT PRIMARY KEY, split TEXT NOT NULL)")
        # Rebuild missing entries for stores written before the registry existed.
        for split in ("train", "valid", "test"):
            sibling = directory.parent / split
            if not (sibling / _MANIFEST).exists():
                db.execute("DELETE FROM owners WHERE split = ?", (split,))
            elif not db.execute("SELECT 1 FROM owners WHERE split = ?", (split,)).fetchone():
                dataset = ShardedGraphDataset(sibling, split=split)
                db.executemany("INSERT INTO owners VALUES (?, ?)",
                               ((json.dumps(r.function_id), split) for r in dataset))
        try:
            db.executemany("INSERT INTO owners VALUES (?, ?)",
                           ((json.dumps(key), manifest.split) for key in ids))
        except sqlite3.IntegrityError as exc:
            raise ValueError("function ID already belongs to another split") from exc
        _publish(directory / _MANIFEST, manifest)


class _ShardWriter:
    """A checkpoint commits only closed, full shards and their input position."""

    def __init__(self, directory, split, shard_size, resume, options):
        self.directory = Path(directory)
        self.checkpoint = self.directory / "graph-progress.json"
        self.manifest_path = self.directory / _MANIFEST
        self.files = ExitStack()
        self.ids = set()
        manifest = _Manifest(version=1, split=split, shard_size=shard_size, count=0)
        if self.directory.name in {"train", "valid", "test"} and self.directory.name != split:
            raise ValueError("directory split mismatch")
        if resume and self.directory.exists():
            self.state = _Checkpoint.model_validate_json(self.checkpoint.read_bytes())
            saved = self.state.manifest
            if saved.split != split or saved.shard_size != shard_size or self.state.options != options:
                raise ValueError("resume requires identical split, shard size, input and extraction options")
            if not self.state.sealed and saved.count % shard_size:
                raise ValueError("checkpoint ends inside a shard")
            if self.manifest_path.exists() and _Manifest.model_validate_json(self.manifest_path.read_bytes()) != saved:
                raise ValueError("manifest disagrees with checkpoint")
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.state = _Checkpoint(manifest=manifest, options=options)
            _publish(self.checkpoint, self.state)
        self.count = self.state.manifest.count
        self.complete = self.manifest_path.exists()

    def restore(self, replay=None):
        for i in range(self.count):
            record = _read_record(self.directory, self.state.manifest, i)
            if replay is not None and next(replay, None) != record:
                raise ValueError(f"resume input changed at record {i}")
            self._register(record)

    def _register(self, record):
        if record.split != self.state.manifest.split:
            raise ValueError(
                f"function {record.function_id!r} belongs to {record.split}, expected {self.state.manifest.split}"
            )
        if record.function_id in self.ids:
            raise ValueError(f"duplicate function ID {record.function_id!r} in {record.split}")
        self.ids.add(record.function_id)

    def add(self, record):
        if self.complete or self.state.sealed:
            raise ValueError("cannot append to a completed store")
        self._register(record)
        size = self.state.manifest.shard_size
        if self.count % size == 0:
            stem = self.directory / f"graph-shard-{self.count // size:06d}"
            self.data = self.files.enter_context(stem.with_suffix(".jsonl").open("wb"))
            self.index = self.files.enter_context(stem.with_suffix(".idx").open("wb"))
        payload = record.model_dump_json().encode("utf-8") + b"\n"
        self.index.write(_INDEX.pack(self.data.tell(), len(payload), crc32(payload)))
        self.data.write(payload)
        self.count += 1
        return self.count % size == 0

    def commit(self, **progress):
        self.files.close()
        manifest = self.state.manifest.model_copy(update={"count": self.count})
        self.state = self.state.model_copy(update={"manifest": manifest, **progress})
        _publish(self.checkpoint, self.state)

    def finish(self, **progress):
        if not self.complete:
            self.commit(sealed=True, **progress)
            _publish_split(self.directory, self.state.manifest, self.ids)


def write_graph_shards(
    records: Iterable[GraphRecord | Mapping],
    out_dir: str | Path,
    *,
    split: Split,
    shard_size: int = 1024,
    resume: bool = False,
) -> int:
    """On resume supply the full iterable. Verify and skip committed records."""
    writer = _ShardWriter(out_dir, split, shard_size, resume, {"mode": "records"})

    def validated():
        for i, raw in enumerate(records):
            if isinstance(raw, GraphRecord):
                yield raw
            elif isinstance(raw, Mapping):
                yield GraphRecord.model_validate({"split": split, **raw})
            else:
                raise ValueError(f"invalid graph record at index {i}")

    rows = validated()
    with writer.files:
        writer.restore(rows)
        for record in rows:
            if writer.add(record):
                writer.commit()
        writer.finish()
    return writer.count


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
        return _read_record(self.directory, self.manifest, index)


def _read_record(directory, manifest, index):
    shard, slot = divmod(index, manifest.shard_size)
    stem = directory / f"graph-shard-{shard:06d}"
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
    if record.split != manifest.split:
        raise ValueError(f"split mismatch for record {index}")
    return record
