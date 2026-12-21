"""Offline training integration using temporary shards and a tiny random encoder."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModel, AutoTokenizer, RobertaConfig, RobertaModel

from backend.ml import config
from backend.ml.evaluation.evaluator import load_model_from_checkpoint
from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards
from backend.ml.models.collate import forward_batch
from backend.ml.training import train
from backend.ml.training.checkpoint import load_checkpoint, save_checkpoint
from backend.ml.training.trainer import Trainer


@pytest.fixture
def build(tmp_path, monkeypatch, synthetic_training_workspace):
    monkeypatch.setenv("CODESENTINEL_GNN_HIDDEN_DIM", "8")
    monkeypatch.setenv("CODESENTINEL_GNN_NUM_LAYERS", "1")
    monkeypatch.setattr(config, "USE_AMP", True)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace(
        pad_token_id=1, unk_token_id=3,
    ))
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *a, **kw: RobertaModel(
        RobertaConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                      num_attention_heads=2, intermediate_size=16), add_pooling_layer=False))
    for split in ("train", "valid"):
        records, rows = [], []
        for i, label in enumerate([1, 0, 0]):
            key = f"{split}-{i}"
            records.append(GraphRecord(function_id=key, split=split, graph=dict(
                label=label, nodes=[dict(id=j, type="IF_MERGE", graph_type="CFG") for j in range(2)],
                edges=[dict(source=0, target=1, type="CFG_LOOP_BACK")])))
            chunk = dict(input_ids=[0, 7, 2], node_ids=[], dfg_to_code=[], dfg_to_dfg=[])
            rows.append(dict(idx=key, target=label, chunks=[chunk] * (i + 1)))
        write_graph_shards(records, tmp_path / split, split=split)
        if split == "train":
            NodeTypeVocabulary.fit(records).save(tmp_path / "node_types.json")
        (tmp_path / f"primevul_{split}_chunked.jsonl").write_text("\n".join(map(json.dumps, reversed(rows))))

    def make(architecture, *flags):
        monkeypatch.setattr(sys, "argv", [
            "train", "--architecture", architecture, "--graph-dir", str(tmp_path),
            "--chunked-dir", str(tmp_path), "--checkpoint-dir", str(tmp_path / "checkpoints"),
            *([] if "--embedding-cache" in flags else ["--structural-only"]),
            "--add-reverse", "--max-nodes", "4", "--batch-size", "3",
            "--eval-batch-size", "3", "--grad-accum", "1", "--num-workers", "0",
            "--epochs", "1", "--no-grad-checkpointing", "--log-every", "1", *flags,
        ])
        with monkeypatch.context() as patch:
            patch.setattr(Trainer, "fit", lambda self: self)
            return train.main()
    return make


def test_hybrid_export_preserves_identity_after_reordering(build, monkeypatch):
    import csv

    monkeypatch.setenv("CODESENTINEL_SAVE_VALID_PREDICTIONS", "1")
    trainer = build("hybrid", "--cpu", "--hybrid-gnn", "rgcn", "--bucket-lengths")
    data = trainer.valid_dataset
    monkeypatch.setattr(trainer, "_eval_loader", lambda d: trainer._graph_loader(d, [[2, 1], [0]]))
    probs, labels = trainer.evaluate(data)
    trainer._write_validation_predictions(1)
    with (trainer.checkpoint_dir / "validation_epoch_01.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert [r["function_id"] for r in rows] == list(data.ids)
    assert [int(r["label"]) for r in rows] == labels[::-1].tolist()
    assert [float(r["probability"]) for r in rows] == probs[::-1].tolist()
    assert trainer.global_step == 0


@pytest.mark.parametrize("arch", ["gatv2", "hybrid"])
def test_bf16_validation_only(build, arch):
    flags = ["--hybrid-gnn", "rgcn", "--bucket-lengths"] if arch == "hybrid" else []
    native = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    if not native:
        flags.append("--cpu")
    trainer = build(arch, "--amp-dtype", "bf16", *flags)
    assert trainer.amp_dtype == torch.bfloat16 and trainer.use_amp == native
    assert not trainer.scaler.is_enabled()
    observed = []
    trainer.model.register_forward_pre_hook(
        lambda *_: observed.append(torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None)
    )
    scores, labels = trainer.evaluate(trainer.valid_dataset)
    assert len(scores) == len(labels) == 3
    assert observed and set(observed) == {torch.bfloat16 if native else None}
    assert trainer.global_step == 0


@pytest.mark.parametrize("arch,backbone", [
    ("gatv2", "gatv2"), ("rgcn", "rgcn"), ("hybrid", "gatv2"), ("hybrid", "rgcn"),
])
def test_graph_fit_resume_and_rebuild(build, arch, backbone):
    flags = ["--cpu", "--hybrid-gnn", backbone, "--loss", "focal" if backbone == "rgcn" else "bce"]
    trainer = build(arch, *flags)
    assert trainer.pos_weight_value == 2 and trainer.monitor == "pr_auc"
    assert trainer.steps_per_epoch == 2 and not trainer.use_amp
    result = trainer.fit()
    assert result["restored_best_weights"] and 0 <= result["best_pr_auc"] <= 1
    resumed = build(arch, *flags, "--resume")
    assert resumed.start_epoch == 1 and resumed.global_step == 2
    assert resumed.best_score == result["best_pr_auc"]
    history = json.loads((trainer.checkpoint_dir / "training_history.json").read_bytes())["history"]
    assert resumed.history == history == result["history"]
    row = history[0]
    assert 0 < row["valid_bce"] < row["valid_weighted_bce"]
    diagnostics = row["gradient_diagnostics"]
    assert diagnostics["pre_clip_norm"]["updates"] == row["optimizer_updates"] == 2
    assert diagnostics["pre_clip_norm"]["clipped"] == row["clipped_updates"]
    assert diagnostics["by_class"]["positive"]["examples"] == 1
    assert diagnostics["by_class"]["negative"]["examples"] == 2
    assert diagnostics["by_positive_count"]["1"]["updates"] == 1
    assert resumed.optimizer.state and resumed.scheduler.state_dict() == trainer.scheduler.state_dict()
    model, _ = load_model_from_checkpoint(trainer.best_path, trainer.device, local_files_only=True)
    assert model.arch_config() == trainer.model.arch_config()
    for param, restored in zip(trainer.model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(param, restored)


@pytest.mark.parametrize("arch,backbone", [
    ("gatv2", "gatv2"), ("rgcn", "rgcn"), ("hybrid", "gatv2"), ("hybrid", "rgcn"),
])
def test_prediction_round_trip(build, tmp_path, monkeypatch, arch, backbone):
    monkeypatch.setenv("CODESENTINEL_GNN_POOLING", "attention")
    trainer = build(arch, "--cpu", "--hybrid-gnn", backbone)
    batch = next(iter(trainer._eval_loader(trainer.valid_dataset)))
    path = tmp_path / "roundtrip.pt"
    with torch.inference_mode():
        expected = forward_batch(trainer.model.eval(), batch, 2).sigmoid()
    save_checkpoint(path, trainer.model, best_threshold=0.37)
    original = path.read_bytes()
    monkeypatch.setenv("CODESENTINEL_GNN_POOLING", "max")
    restored, payload = load_model_from_checkpoint(path, trainer.device, local_files_only=True)
    assert payload["config"]["graph_checkpoint_version"] == 1
    assert payload["best_threshold"] == 0.37
    assert restored.arch_config() == trainer.model.arch_config()
    with torch.inference_mode():
        actual = forward_batch(restored.eval(), batch, 2).sigmoid()
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="architecture"):
        load_checkpoint(path, model=build(arch, "--cpu", "--hybrid-gnn", backbone).model)
    assert path.read_bytes() == original


def test_split_cache_directory(build, tmp_path):
    trainer = build("gatv2", "--cpu", "--embedding-cache", str(tmp_path), "--no-amp")
    assert trainer.train_dataset.dataset.cache_path == tmp_path / "train.sqlite3"
    assert trainer.valid_dataset.dataset.cache_path == tmp_path / "valid.sqlite3"
    shared = tmp_path / "shared.sqlite3"
    trainer = build("rgcn", "--cpu", "--embedding-cache", str(shared))
    assert trainer.train_dataset.dataset.cache_path == trainer.valid_dataset.dataset.cache_path == shared


def test_graph_resume_skips_packed_batches(build):
    trainer = build("gatv2", "--cpu")
    batches = list(trainer._train_loader(0))
    trainer._save_latest(0, 1)
    resumed = build("gatv2", "--cpu", "--resume")
    remaining, = resumed._train_loader(resumed.start_epoch, resumed.start_batch)
    assert remaining["graphs"].function_id == batches[1]["graphs"].function_id
    with pytest.raises(ValueError, match="batching"):
        build("gatv2", "--cpu", "--resume", "--max-nodes", "6")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("arch", ["gatv2", "rgcn", "hybrid"])
def test_cuda_amp(build, arch):
    trainer = build(arch)
    assert trainer.use_amp and trainer.scaler.is_enabled()
    batch = trainer._to_device(next(iter(trainer._train_loader(0))))
    assert batch["graphs"].x.is_cuda
    logits, losses, mean = trainer._forward_with_oom_retry(batch, batch["targets"], 2)
    assert logits.shape == losses.shape == (2,) and torch.isfinite(mean)
    trainer.scaler.scale(mean).backward()
    assert trainer.model.classifier.weight.grad is not None
    if arch == "hybrid":
        assert trainer.model.gnn.projection[0].weight.grad is not None
        assert next(trainer.model.transformer.encoder.parameters()).grad is not None
