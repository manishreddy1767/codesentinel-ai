"""Synthetic optimizer and accumulation checks. No pretrained weights or datasets."""

import json

import pytest
import torch
from torch import nn

from backend.ml.training.trainer import Trainer


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, input_ids, **kwargs):
        return self.weight * input_ids


def collate(rows):
    x, y = torch.tensor(rows, dtype=torch.float32).T
    return dict(input_ids=x, attention_mask=None, function_index=None,
                targets=y, num_chunks=torch.ones_like(y))


def trainer(tmp_path, **options):
    rows = [(1, 0), (2, 1), (3, 0), (4, 0), (5, 0)]
    return Trainer(TinyClassifier(), rows, rows, collate, torch.device("cpu"),
                   pos_weight=4, checkpoint_dir=tmp_path, epochs=2, batch_size=2,
                   checkpoint_every=1, log_every=0, gpu_log_every=0,
                   high_loss_threshold=0, **options)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_real_scaler_backoff_growth_and_resume(tmp_path, bad):
    t = trainer(tmp_path)
    t.scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)
    w = t.model.weight
    start = t.scheduler.last_epoch
    # Finite loss, invalid backward pass. No parameter, schedule or moment change.
    hook = w.register_hook(lambda g: torch.full_like(g, bad))
    t.scaler.scale(w.square()).backward()
    hook.remove()
    assert not t._optimizer_step()
    assert t.scaler.get_scale() == 4 and t.amp_skips == 1
    assert t.scheduler.last_epoch == start and t.global_step == 0
    assert not t.optimizer.state and w.item() == 0.25 and w.grad is None
    t.scaler.scale(w.square()).backward()
    assert t._optimizer_step()
    assert t.scheduler.last_epoch == start + 1 and t.global_step == 1
    assert t.scaler.get_scale() == 8 and t.optimizer.state[w]["step"] == 1
    t._save_latest(0, 2)
    restored = trainer(tmp_path)
    restored.scaler = torch.amp.GradScaler("cpu")
    assert restored.maybe_resume()
    assert restored.amp_skips == restored.global_step == 1
    assert restored.scheduler.last_epoch == t.scheduler.last_epoch
    assert restored.scaler.state_dict() == t.scaler.state_dict()


def test_skipped_update_never_triggers_periodic_checkpoint(tmp_path, monkeypatch):
    t = trainer(tmp_path)
    t.scaler = torch.amp.GradScaler("cpu", init_scale=8)
    saved = []
    monkeypatch.setattr(t, "_save_latest", lambda epoch, batch: saved.append(batch))
    factors = iter([1, float("inf"), 1])
    t.model.weight.register_hook(lambda g: g * next(factors))
    stats = t.train_epoch(0)
    assert saved == [1, 3]
    assert stats["optimizer_updates"] == t.global_step == 2
    assert stats["amp_skips"] == 1 and stats["loss_scale"] == 4
    diagnostics = stats["gradient_diagnostics"]
    assert diagnostics["pre_clip_norm"]["updates"] == 2
    assert sum(group["examples"] for group in diagnostics["by_class"].values()) == 3


@pytest.mark.parametrize("graph_budget", [None, (3, 4)])
def test_short_uneven_window_matches_full_weighted_bce(tmp_path, graph_budget):
    t = trainer(tmp_path, grad_accum_steps=4, max_grad_norm=100)
    if graph_budget:
        from backend.ml.graphs.batching import GraphBudgetBatchSampler

        class Rows(list):
            def graph_size(self, i):
                return (3 if i == 0 else 1), 1

        t.train_dataset = Rows(t.train_dataset)
        t.graph_budget = graph_budget
        t.train_sampler = GraphBudgetBatchSampler(t.train_dataset, max_nodes=3, max_edges=4, max_graphs=2)
    assert sorted(i for batch in t._train_loader(0) for i in batch["input_ids"].tolist()) == [1, 2, 3, 4, 5]
    x, y = torch.tensor(t.train_dataset, dtype=torch.float32).T
    w = t.model.weight.detach().clone().requires_grad_()
    reference = nn.functional.binary_cross_entropy_with_logits(w*x, y, pos_weight=torch.tensor(4.))
    reference.backward()
    observed = []
    t.optimizer.register_step_pre_hook(lambda *args: observed.append(t.model.weight.grad.item()))
    stats = t.train_epoch(0)
    assert observed == pytest.approx([w.grad.item()])
    assert stats["loss"] == pytest.approx(reference.item())
    diag = stats["gradient_diagnostics"]
    assert diag["by_window"]["mixed"]["p95"] == pytest.approx(abs(w.grad.item()))
    assert diag["by_window"]["negative_only"]["p50"] is None
    assert diag["by_class"]["negative"]["examples"] == 4
    assert diag["by_class"]["positive"]["examples"] == 1
    probs = (w.detach()*x).sigmoid()
    assert diag["by_class"]["positive"]["mean_abs_logit_gradient"] == pytest.approx(
        4 * (1 - probs[1].item()))
    assert diag["by_class"]["negative"]["mean_abs_logit_gradient"] == pytest.approx(
        probs[y == 0].mean().item())


def test_validation_bce_uses_logits_and_function_counts(tmp_path):
    t = trainer(tmp_path, eval_batch_size=2)
    rows = [(400, 0), (-400, 1), (0, 1)]
    probs, labels = t.evaluate(rows)
    assert labels.tolist() == [0, 1, 1]
    assert probs.tolist() == [1, 0, .5]
    assert t.last_eval_bce["bce"] == pytest.approx((200 + 0.69314718) / 3)
    assert t.last_eval_bce["weighted_bce"] == pytest.approx((500 + 4*0.69314718) / 3)


def test_gradient_percentiles_and_clip_boundary():
    from backend.ml.training.gradient_diagnostics import summarize_gradients

    d = summarize_gradients([(1., 2, 0, 1., 0.), (3., 1, 1, 1., 1.),
                             (5., 0, 1, 0., 1.)], 3)
    summary = d["pre_clip_norm"]
    assert summary["clipped"] == 1 and summary["clip_fraction"] == pytest.approx(1/3)
    assert [summary[k] for k in ("p25", "p50", "p75", "p90", "p95", "p99")] == pytest.approx(
        [2, 3, 4, 4.6, 4.8, 4.96])
    assert d["by_window"]["positive_only"]["clipped"] == 1
    assert d["by_window"]["mixed"]["clipped"] == 0
    json.dumps(summarize_gradients([], 3), allow_nan=False)


def test_partial_gradient_history_survives_resume(tmp_path, monkeypatch):
    t = trainer(tmp_path, grad_accum_steps=2, max_grad_norm=.1)
    save = t._save_latest
    monkeypatch.setattr(t, "_save_latest", lambda e, i: save(e, i) if i == 2 else None)
    full = t.train_epoch(0)
    resumed = trainer(tmp_path, grad_accum_steps=2, max_grad_norm=.1)
    assert resumed.maybe_resume() and resumed.start_batch == 2
    actual = resumed.train_epoch(0, resumed.start_batch)
    for key in ("gradient_diagnostics", "optimizer_updates", "clipped_updates", "loss", "batches"):
        assert actual[key] == full[key]
    torch.testing.assert_close(t.model.weight, resumed.model.weight)


def test_diagnostics_remove_amp_scale_and_use_preclip_norm(tmp_path):
    t = trainer(tmp_path, grad_accum_steps=3, max_grad_norm=0.01)
    t.scaler = torch.amp.GradScaler("cpu", init_scale=16, growth_interval=1)
    d = t.train_epoch(0)["gradient_diagnostics"]
    assert t.scaler.get_scale() == 32
    assert d["pre_clip_norm"]["p50"] > .01
    assert d["pre_clip_norm"]["clipped"] == 1
    assert d["by_class"]["positive"]["mean_abs_logit_gradient"] == pytest.approx(
        4 * torch.sigmoid(torch.tensor(-.5)).item())


def test_legacy_checkpoint_no_diagnostics(tmp_path):
    t = trainer(tmp_path)
    t._save_latest(0, 0)
    payload = torch.load(t.latest_path, weights_only=False)
    payload["extra"].pop("partial_epoch")
    payload["extra"]["history"] = [{"epoch": 1, "train_loss": 1.0}]
    torch.save(payload, t.latest_path)
    restored = trainer(tmp_path)
    assert restored.maybe_resume()
    assert restored.history == payload["extra"]["history"]
    assert restored._partial_epoch == {}


def test_forward_oom_retry_keeps_existing_gradient(tmp_path, monkeypatch):
    t = trainer(tmp_path)
    t.model.chunk_micro_batch = 2
    t.model.weight.grad = torch.tensor(1.)
    forward = t.model.forward

    def retry(**kwargs):
        if t.model.chunk_micro_batch == 2:
            raise torch.cuda.OutOfMemoryError()
        return forward(**kwargs)

    monkeypatch.setattr(t.model, "forward", retry)
    batch = collate(t.train_dataset)
    assert t._forward_with_oom_retry(batch, batch["targets"], 5) is not None
    assert t.model.weight.grad.item() == 1 and t.oom_retries == 1


@pytest.mark.parametrize("labels,expected", [([0, 0, 1], 2), ([1, 1], 1), ([0, 0], 1)])
def test_dataset_weight_and_subset(tmp_path, labels, expected):
    from backend.ml.models.dataset import ChunkedFunctionDataset
    from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
    from backend.ml.training.train import _Subset

    path = tmp_path / "functions.jsonl"
    for cls in (ChunkedFunctionDataset, GraphCodeBERTDataset):
        chunk = [0, 2] if cls is ChunkedFunctionDataset else dict(
            input_ids=[0, 2], node_ids=[], dfg_to_code=[], dfg_to_dfg=[])
        path.write_text("\n".join(json.dumps(dict(target=y, chunks=[chunk])) for y in labels))
        dataset = cls(path)
        assert dataset.pos_weight() == expected
        assert _Subset(dataset, len(labels)).pos_weight() == expected


def test_unscaled_nonfinite_gradient_aborts_before_mutation(tmp_path):
    t = trainer(tmp_path)
    w = t.model.weight
    w.grad = torch.tensor(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite gradient"):
        t._optimizer_step()
    assert not t.optimizer.state and t.global_step == 0
    assert w.item() == 0.25 and w.grad is None


def test_norm_overflow_is_not_a_scaler_skip(tmp_path):
    t = trainer(tmp_path)
    t.model.weight.data = torch.ones(2)
    t.scaler = torch.amp.GradScaler("cpu", init_scale=1)
    t.scaler.scale(t.model.weight.sum()).backward()
    t.model.weight.grad.fill_(1e30)
    with pytest.raises(RuntimeError, match="Non-finite gradient"):
        t._optimizer_step()
    assert not t.optimizer.state and t.global_step == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("arch", [
    "codebert", "graphcodebert", "gatv2", "rgcn", "hybrid-gatv2", "hybrid-rgcn",
])
def test_cuda_architecture_clipping_and_overflow(tmp_path, arch):
    from types import SimpleNamespace

    from torch_geometric.data import Batch, Data
    from transformers import RobertaConfig, RobertaModel

    from backend.ml.embeddings.graphcodebert import DFGAlignment
    from backend.ml.models.codebert_classifier import HierarchicalCodeBERTClassifier
    from backend.ml.models.collate import make_collate_fn
    from backend.ml.models.gatv2_classifier import GATv2Classifier
    from backend.ml.models.gnn_config import GNNConfig
    from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier
    from backend.ml.models.graphcodebert_dataset import collate_graphcodebert
    from backend.ml.models.hybrid_classifier import HybridClassifier
    from backend.ml.models.rgcn_classifier import RGCNClassifier

    torch.manual_seed(42)
    rows = [dict(chunks=[[0, 5, 2]], target=label) for label in (0, 1)]
    batch = make_collate_fn(1)(rows)
    if "bert" in arch or "hybrid" in arch:
        encoder = RobertaModel(RobertaConfig(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=16), add_pooling_layer=False)
        if arch == "codebert":
            model = HierarchicalCodeBERTClassifier(encoder=encoder)
        else:
            model = HierarchicalGraphCodeBERTClassifier(encoder=encoder)
            for row in rows:
                row.update(chunks=[DFGAlignment([0, 5, 2], [], [], [])], truncated=False)
            batch = collate_graphcodebert(rows, tokenizer=SimpleNamespace(pad_token_id=1, unk_token_id=3))
    if "bert" not in arch:
        gnn = GATv2Classifier if "gatv2" in arch else RGCNClassifier
        graph_model = gnn(GNNConfig(hidden_dim=8, num_layers=1))
        if "hybrid" in arch:
            model = HybridClassifier(model, graph_model)
        else:
            model = graph_model
            batch = {"targets": batch["targets"]}
        batch["graphs"] = Batch.from_data_list([
            Data(x=torch.randn(3, 773), edge_index=torch.tensor([[0, 1], [1, 2]]),
                 edge_type=torch.tensor([1, 2])) for _ in rows])
    t = Trainer(model, rows, rows, collate, torch.device("cuda"), pos_weight=4,
                checkpoint_dir=tmp_path, max_grad_norm=0.01, use_amp=True)
    t.scaler = torch.amp.GradScaler("cuda", init_scale=8)
    batch = t._to_device(batch)
    norms = []

    def inspect(opt, args, kwargs):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norms.append(torch.nn.utils.get_total_norm(grads).item())

    t.optimizer.register_step_pre_hook(inspect)
    start = t.scheduler.last_epoch
    for bad in (True, False):
        _, _, loss = t._forward_with_oom_retry(batch, batch["targets"], 2)
        t.scaler.scale(loss).backward()
        if bad:
            model.classifier.weight.grad.fill_(float("inf"))
        else:
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            model.classifier.weight.grad.fill_(4.)
        assert t._optimizer_step() is not bad
        assert all(p.grad is None for p in model.parameters())
    assert t.clipped_updates == 1 and t.max_unclipped_norm > 1
    assert norms == pytest.approx([0.01], abs=1e-6)
    assert t.global_step == t.amp_skips == 1 and t.scheduler.last_epoch == start + 1
