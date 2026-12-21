"""Synthetic training integration tests without a training loop or downloads."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModel, AutoTokenizer, RobertaConfig, RobertaModel

from backend.ml import config
from backend.ml.evaluation.evaluator import load_model_from_checkpoint, predict
from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
from backend.ml.training import checkpoint, train
from backend.ml.training.trainer import Trainer


@pytest.fixture
def synthetic(tmp_path, monkeypatch, synthetic_training_workspace):
    def encoder(*args, **kwargs):
        return RobertaModel(RobertaConfig(
            vocab_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, hidden_dropout_prob=0, attention_probs_dropout_prob=0,
        ), add_pooling_layer=False)

    monkeypatch.setattr(AutoModel, "from_pretrained", encoder)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace(
        pad_token_id=1, unk_token_id=3,
    ))
    graph = {
        "input_ids": [0, 5, 6, 5, 2], "node_ids": [10, 11],
        "dfg_to_code": [[1, 2], [3, 4]], "dfg_to_dfg": [[], [0]],
    }
    plain = {"input_ids": [0, 7, 2], "node_ids": [], "dfg_to_code": [], "dfg_to_dfg": []}
    rows = [{"target": 1, "chunks": [graph, plain]}, {"target": 0, "chunks": [plain]},
            {"target": 0, "chunks": [graph]}]
    for split in ("train", "valid"):
        path = tmp_path / f"primevul_{split}_chunked.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def build(*options):
        monkeypatch.setattr(sys, "argv", [
            "train", "--architecture", "graphcodebert", "--chunked-dir", str(tmp_path),
            "--checkpoint-dir", str(tmp_path / "checkpoints"), "--local-files-only",
            "--batch-size", "3", "--eval-batch-size", "3", "--num-workers", "0",
            "--no-grad-checkpointing", *options,
        ])
        # Exercise actual CLI construction and resume, never run fit.
        monkeypatch.setattr(Trainer, "fit", lambda self: self)
        return train.main()

    return build


def test_model_selection_and_separate_defaults(monkeypatch):
    monkeypatch.setattr(config, "MODEL_NAME", "microsoft/codebert-base")
    base = train.parse_training_args([])
    assert base.architecture == "codebert" and base.model == config.MODEL_NAME
    assert base.checkpoint_dir == config.CHECKPOINT_DIR
    assert base.chunked_dir == config.CHUNKED_DIR
    graph = train.parse_training_args(["--model", "microsoft/graphcodebert-base"])
    assert graph.architecture == "graphcodebert"
    assert graph.chunked_dir != base.chunked_dir and graph.checkpoint_dir != base.checkpoint_dir
    assert train.parse_training_args(["--model", "graphcodebert"]).model == graph.model


@pytest.mark.parametrize("loss", ["bce", "focal"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
])
def test_graph_forward_loss_and_validation(synthetic, loss, device, monkeypatch):
    monkeypatch.setattr(config, "USE_AMP", True)
    trainer = synthetic("--loss", loss, *(["--cpu"] if device == "cpu" else []))
    assert isinstance(trainer.model, HierarchicalGraphCodeBERTClassifier)
    assert trainer.train_dataset.class_counts() == (2, 1)
    assert trainer.train_dataset.total_chunks() == 4
    assert trainer.pos_weight_value == 2
    assert trainer.loss_name == loss and trainer.monitor == "pr_auc"
    assert trainer.use_amp == trainer.scaler.is_enabled() == (device == "cuda")
    batch = trainer._to_device(next(iter(trainer._train_loader(0))))
    assert batch["position_idx"].device.type == device
    assert len(batch["dfg_to_code"]) == 4
    logits, losses, mean = trainer._forward_with_oom_retry(batch, batch["targets"], 3)
    assert logits.shape == losses.shape == (3,)
    assert torch.isfinite(mean)
    trainer.scaler.scale(mean).backward()
    assert trainer.model.classifier.weight.grad is not None
    probs, targets = trainer.evaluate(trainer.valid_dataset)
    assert targets.tolist() == [1, 0, 0]
    assert probs.shape == targets.shape


def test_graph_resume_and_evaluator(synthetic):
    trainer = synthetic("--cpu", "--limit-train", "2", "--monitor", "pr_auc")
    assert trainer.train_dataset.class_counts() == (1, 1)
    assert trainer.train_dataset.total_chunks() == 3
    trainer.best_score = 0.65
    trainer.global_step = 7
    trainer._save_latest(epoch=2, batch_in_epoch=1)
    resumed = synthetic("--cpu", "--limit-train", "2", "--resume")
    assert (resumed.start_epoch, resumed.start_batch, resumed.global_step) == (2, 1, 7)
    assert resumed.monitor == "pr_auc" and resumed.best_score == 0.65
    torch.testing.assert_close(resumed.model.classifier.weight, trainer.model.classifier.weight)
    model, payload = load_model_from_checkpoint(trainer.latest_path, trainer.device, local_files_only=True)
    assert isinstance(model, HierarchicalGraphCodeBERTClassifier)
    assert payload["config"]["model_name"] == "microsoft/graphcodebert-base"
    expected, _ = resumed.evaluate(resumed.valid_dataset)
    actual, _ = predict(model, resumed.valid_dataset, resumed.collate_fn, resumed.device, batch_size=3)
    torch.testing.assert_close(actual, expected)
    baseline = train.HierarchicalCodeBERTClassifier(encoder=model.encoder)
    with pytest.raises(ValueError, match="architecture"):
        checkpoint.load_checkpoint(trainer.latest_path, model=baseline)


def test_graph_metadata_does_not_tokenize(tmp_path):
    path = tmp_path / "on_demand.jsonl"
    path.write_text(json.dumps({"func": "int f(){}", "dfg": {"nodes": [], "edges": []}, "target": 0}))
    dataset = GraphCodeBERTDataset(path, tokenizer=object())
    assert dataset.class_counts() == (1, 0)
    assert dataset.pos_weight() == 1.0
    assert dataset.total_chunks() is None
