"""
Reusable evaluation routine shared by validation and final testing.

Kept separate from Trainer so that evaluating a saved checkpoint never has to
construct an optimizer, a scheduler or a training dataset.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.ml import config
from backend.ml.models.collate import batch_to_device, forward_batch
from backend.ml.training.metrics import compute_metrics


@torch.no_grad()
def predict(
    model,
    dataset,
    collate_fn,
    device,
    batch_size: int = config.EVAL_BATCH_SIZE,
    use_amp: bool | None = None,
    num_workers: int = 0,
    progress_every: int = 50,
):
    """
    Run inference and return ``(probabilities, targets)`` as numpy arrays.

    Evaluation invariants: ``model.eval()``, ``torch.no_grad()``, no shuffling,
    no resampling, no augmentation. The dataset is consumed exactly as given.
    """

    if use_amp is None:
        use_amp = config.USE_AMP and device.type == "cuda"
    else:
        use_amp = use_amp and device.type == "cuda"

    model = model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    all_probabilities = []
    all_targets = []

    for index, batch in enumerate(loader):
        batch = batch_to_device(batch, device)
        function_count = batch["targets"].size(0)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = forward_batch(model, batch, function_count)

        # Upcast before sigmoid so fp16 does not saturate probabilities.
        probabilities = torch.sigmoid(logits.float())

        all_probabilities.append(probabilities.cpu().numpy())
        all_targets.append(batch["targets"].cpu().numpy())

        if progress_every and index and index % progress_every == 0:
            print(f"    ...{index * batch_size} functions")

    return (
        np.concatenate(all_probabilities),
        np.concatenate(all_targets).astype(np.int64),
    )


def evaluate_at_threshold(probabilities, targets, threshold: float, title: str):
    metrics = compute_metrics(probabilities, targets, threshold)
    print("\n" + metrics.format(title))
    return metrics


def load_model_from_checkpoint(path, device, chunk_micro_batch=None, *, local_files_only=False):
    """
    Rebuild the classifier and load weights from a checkpoint.

    The architecture settings recorded in the checkpoint take precedence over
    the current config, so evaluating an old checkpoint cannot silently use a
    different pooling strategy than the one it was trained with.
    """

    from backend.ml.training.checkpoint import load_checkpoint

    payload = load_checkpoint(path)
    saved = payload.get("config", {})

    model = _build_classifier(saved, chunk_micro_batch, local_files_only)

    # strict=True: a checkpoint whose recorded architecture disagrees with its
    # weights must fail loudly here rather than evaluate a half-loaded model.
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)

    return model, payload


def _build_classifier(saved, chunk_micro_batch, local_files_only):
    from backend.ml.models.codebert_classifier import HierarchicalCodeBERTClassifier

    architecture = saved.get("architecture")
    if architecture == "HybridClassifier":
        from backend.ml.models.hybrid_classifier import HybridClassifier

        if (saved["transformer"].get("architecture") != "HierarchicalGraphCodeBERTClassifier"
                or saved["graph"].get("architecture") not in {"GATv2Classifier", "RGCNClassifier"}):
            raise ValueError("invalid hybrid branch architecture")
        return HybridClassifier(
            _build_classifier(saved["transformer"], chunk_micro_batch, local_files_only),
            _build_classifier(saved["graph"], chunk_micro_batch, local_files_only),
            saved["dropout"],
        )
    if architecture in {"GATv2Classifier", "RGCNClassifier"}:
        from backend.ml.models.gatv2_classifier import GATv2Classifier
        from backend.ml.models.gnn_config import GNNConfig
        from backend.ml.models.rgcn_classifier import RGCNClassifier

        settings = GNNConfig(**{key: saved[key] for key in GNNConfig.model_fields})
        if architecture == "GATv2Classifier":
            return GATv2Classifier(settings, heads=saved["heads"])
        return RGCNClassifier(settings)

    classifier = HierarchicalCodeBERTClassifier
    if saved.get("architecture") == "HierarchicalGraphCodeBERTClassifier":
        from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier

        classifier = HierarchicalGraphCodeBERTClassifier
    return classifier(
        local_files_only=local_files_only,
        model_name=saved.get("model_name", config.MODEL_NAME),
        chunk_pooling=saved.get("chunk_pooling", config.CHUNK_POOLING),
        function_pooling=saved.get("function_pooling", config.FUNCTION_POOLING),
        dropout=saved.get("dropout", config.CLASSIFIER_DROPOUT),
        gradient_checkpointing=False,
        chunk_micro_batch=chunk_micro_batch or config.CHUNK_MICRO_BATCH,
    )
