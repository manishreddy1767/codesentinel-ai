"""Temporary synthetic functions only. No pretrained tokenizer or encoder."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from backend.ml.embeddings.graphcodebert import DFGAlignment
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset, make_graphcodebert_collate_fn

TOKENIZER = SimpleNamespace(pad_token_id=1, unk_token_id=3)
PLAIN = DFGAlignment([0, 9, 2], [], [], [])
GRAPH = DFGAlignment([0, 4, 5, 6, 4, 2], [15, 21], [(1, 3), (4, 5)], [[], [0]])


def records(tmp_path, *rows):
    path = tmp_path / "synthetic.jsonl"
    path.write_bytes(b"\r\n\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in rows))
    return path


def test_lazy_offsets_and_chunk_cap(tmp_path):
    path = records(tmp_path, {"comment": "π", "target": 0, "chunks": [asdict(PLAIN), asdict(GRAPH)]},
                   {"target": 1, "chunks": [asdict(GRAPH)]})
    with path.open("ab") as stream:
        stream.write(b"\n{broken")
    dataset = GraphCodeBERTDataset(path, max_chunks=1)
    assert len(dataset) == 3
    assert dataset[1]["chunks"] == [GRAPH]
    assert dataset[0]["chunks"] == [PLAIN]
    assert dataset[0]["truncated"] and not dataset[1]["truncated"]
    with pytest.raises(json.JSONDecodeError):
        dataset[2]


def test_mixed_function_batch_and_short_final_batch(tmp_path):
    path = records(
        tmp_path,
        {"target": 1, "chunks": [asdict(GRAPH), asdict(PLAIN)]},
        {"target": 0, "chunks": [asdict(GRAPH)], "truncated": True},
        {"target": 0, "chunks": [asdict(PLAIN)]},
    )
    loader = DataLoader(GraphCodeBERTDataset(path), batch_size=2, collate_fn=make_graphcodebert_collate_fn(TOKENIZER))
    batch, last = loader
    assert batch["function_index"].tolist() == [0, 0, 1]
    assert batch["num_chunks"].tolist() == [2, 1]
    assert batch["targets"].dtype == torch.float32
    assert batch["targets"].tolist() == [1, 0]
    assert batch["truncated"].tolist() == [False, True]
    assert batch["input_ids"].shape == batch["position_idx"].shape == (3, 8)
    assert batch["input_ids"][1].tolist() == [0, 9, 2, 1, 1, 1, 1, 1]
    assert batch["position_idx"][0].tolist() == [2, 3, 4, 5, 6, 7, 0, 0]
    assert batch["position_idx"][1].tolist() == [2, 3, 4, 1, 1, 1, 1, 1]
    for field in ("node_ids", "dfg_to_code", "dfg_to_dfg"):
        assert batch[field] == [getattr(GRAPH, field), [], getattr(GRAPH, field)]
    mask = batch["attention_mask"]
    assert mask.dtype == torch.bool and mask.shape == (3, 8, 8)
    assert mask[0, 7, 6] and not mask[0, 6, 7]
    assert mask[0, 6, 1:3].all() and mask[0, 1:3, 6].all()
    assert torch.equal(mask[0], mask[2])
    assert not mask[1, 3:].any() and not mask[1, :, 3:].any()
    assert last["attention_mask"].shape == (1, 3, 3)
    assert last["function_index"].tolist() == [0]


def test_on_demand_sliding_windows(tmp_path):
    class CharacterTokenizer:
        is_fast = True
        bos_token_id, eos_token_id = 0, 2
        calls = 0

        def __call__(self, code, **kwargs):
            self.calls += 1
            return {
                "input_ids": [0, *map(ord, code), 2],
                "offset_mapping": [(0, 0), *((i, i + 1) for i in range(len(code))), (0, 0)],
            }

    tokenizer = CharacterTokenizer()
    dfg = {
        "nodes": [
            {"id": 4, "variable": "x", "start_byte": 0, "end_byte": 1},
            {"id": 8, "variable": "x", "start_byte": 4, "end_byte": 5},
        ],
        "edges": [{"source": 4, "target": 8}],
    }
    path = records(tmp_path, {"func": "x = x + 1;", "dfg": dfg, "target": 0})
    dataset = GraphCodeBERTDataset(path, tokenizer, max_length=9, overlap=1, max_chunks=2)
    assert tokenizer.calls == 0
    batch = make_graphcodebert_collate_fn(TOKENIZER, max_length=9)([dataset[0]])
    assert tokenizer.calls == 1
    assert batch["function_index"].tolist() == [0, 0]
    assert batch["node_ids"] == [[4, 8], [8]]
    assert batch["dfg_to_dfg"] == [[[], [0]], [[]]]
    assert batch["dfg_to_code"][1] == [(1, 2)]
    assert batch["attention_mask"].shape == (2, 9, 9)
    assert batch["truncated"].tolist() == [False]


def test_batch_rejects_invalid_mappings_and_overflow():
    collate = make_graphcodebert_collate_fn(TOKENIZER, max_length=8)
    with pytest.raises(ValueError, match="nonempty"):
        collate([{"target": 0, "chunks": []}])
    with pytest.raises(ValueError, match="dependency"):
        collate([{"target": 1, "chunks": [DFGAlignment([0, 4, 2], [2], [(1, 2)], [[1]])]}])
    with pytest.raises(ValueError, match="context"):
        make_graphcodebert_collate_fn(TOKENIZER, max_length=7)([{"target": 1, "chunks": [GRAPH]}])
