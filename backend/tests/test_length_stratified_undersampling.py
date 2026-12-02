import json

import pytest

from backend.ml.preprocessing.undersample_chunked import undersample


class _Tokenizer:
    bos_token_id = 0
    eos_token_id = 2

    def __call__(self, code, **_kwargs):
        return {"input_ids": list(range(len(code.split())))}


def _write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_chunking_records_character_length_for_length_stratification(tmp_path):
    from backend.ml.preprocessing.chunk_dataset import process_split

    source = tmp_path / "primevul_train.jsonl"
    output = tmp_path / "primevul_train_chunked.jsonl"
    code = "def f(): return 1"
    _write_jsonl(source, [{"func": code, "target": 1, "idx": 1}])

    process_split("train", source, output, _Tokenizer())

    chunked = json.loads(output.read_text(encoding="utf-8").strip())
    assert chunked["char_length"] == len(code)


def test_length_stratified_undersampling_balances_each_length_bin(tmp_path):
    source = tmp_path / "primevul_train_chunked.jsonl"
    output = tmp_path / "primevul_train_chunked_under10.jsonl"
    records = [
        {"target": 1, "char_length": 100},
        {"target": 1, "char_length": 200},
        {"target": 0, "char_length": 120},
        {"target": 0, "char_length": 140},
        {"target": 0, "char_length": 160},
        {"target": 0, "char_length": 180},
        {"target": 0, "char_length": 220},
        {"target": 1, "char_length": 500},
        {"target": 0, "char_length": 400},
        {"target": 0, "char_length": 600},
        {"target": 0, "char_length": 700},
    ]
    _write_jsonl(source, records)

    stats = undersample(
        source,
        output,
        ratio=1,
        seed=42,
        dry_run=False,
        length_boundaries=(360,),
    )

    assert stats["strata"]["<360"] == {
        "input_positive": 2,
        "input_negative": 5,
        "kept_positive": 2,
        "kept_negative": 2,
    }
    assert stats["strata"]["360+"] == {
        "input_positive": 1,
        "input_negative": 3,
        "kept_positive": 1,
        "kept_negative": 1,
    }
    kept = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert sum(record["target"] == 1 for record in kept) == 3
    assert sum(record["target"] == 0 for record in kept) == 3


def test_length_stratified_undersampling_requires_lengths(tmp_path):
    source = tmp_path / "primevul_train_chunked.jsonl"
    output = tmp_path / "output.jsonl"
    _write_jsonl(source, [{"target": 1}, {"target": 0}])

    with pytest.raises(ValueError, match="requires char_length"):
        undersample(
            source,
            output,
            ratio=1,
            seed=42,
            dry_run=True,
            length_boundaries=(360,),
        )


def test_length_boundaries_must_be_sorted_unique_and_positive(tmp_path):
    source = tmp_path / "primevul_train_chunked.jsonl"
    output = tmp_path / "output.jsonl"
    _write_jsonl(source, [{"target": 1, "char_length": 20}])

    with pytest.raises(ValueError, match="positive, unique and increasing"):
        undersample(
            source,
            output,
            ratio=1,
            seed=42,
            dry_run=True,
            length_boundaries=(360, 100),
        )
