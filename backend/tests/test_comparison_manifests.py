import json

import pytest

from backend.ml.graphs.extraction import extract_shards
from backend.ml.preprocessing.comparison_manifests import (
    build,
    development_manifest,
    final_evaluation_manifest,
)


def inputs(tmp_path, *, overlap=None):
    store = tmp_path / "graphs"
    for split, fid in (("train", 1), ("valid", "1"), ("test", 3)):
        source = tmp_path / f"primevul_{split}.jsonl"
        rows = [
            dict(idx=split, target=0, project=split, func="void broken(){"),
            dict(idx=fid, target=1, project=split, func="int f(){return 1;}"),
        ]
        if split == "test" and overlap:
            rows[0][overlap] = "train"
        source.write_text("\n".join(map(json.dumps, rows)))
        extract_shards(source, store / split, split=split)
    return store


def test_shared_order_exclusion_sealing_and_integrity(tmp_path):
    store = inputs(tmp_path)
    out = tmp_path / "output"
    stats = build(tmp_path, store, out)
    assert stats == build(tmp_path, store, tmp_path / "repeat")
    assert stats["train"]["reasons"] == {"parse_failure": 1}
    assert list(development_manifest("train", out)) == [
        dict(function_id=1, split="train", source_line=2, graph_index=0)]
    assert next(development_manifest("valid", out))["function_id"] == "1"
    with pytest.raises(ValueError, match="development"):
        development_manifest("test", out)
    item, = final_evaluation_manifest(out)
    assert item == dict(function_id=3, split="test", source_line=2, graph_index=0)
    (out / "development/train.jsonl").write_bytes((out / "final_evaluation/test.jsonl").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        list(development_manifest("train", out))


@pytest.mark.parametrize("field", ["idx", "project", "target"])
def test_mismatch_blocks_publication(tmp_path, field):
    store = inputs(tmp_path, overlap=field if field != "target" else None)
    if field == "target":
        path = tmp_path / "primevul_train.jsonl"
        path.write_text(path.read_text().replace('"target": 1', '"target": 0'))
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="overlap|duplicate ID|mismatch"):
        build(tmp_path, store, out)
    assert not out.exists()
