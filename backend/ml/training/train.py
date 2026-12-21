"""
Training entrypoint.

    python -m backend.ml.training.train
    python -m backend.ml.training.train --epochs 3 --batch-size 4
    python -m backend.ml.training.train --resume
    python -m backend.ml.training.train --limit-train 200 --limit-valid 100
    python -m backend.ml.training.train --architecture graphcodebert --chunked-dir data/graphcodebert/chunked

GraphCodeBERT expects primevul_{train,valid}_chunked.jsonl with serialized
DFGAlignment chunks or func/dfg records. Its defaults use graphcodebert/
under the configured chunk and checkpoint directories. The test split is never loaded.
"""

import argparse
from pathlib import Path

from backend.ml import config
from backend.ml.models.codebert_classifier import HierarchicalCodeBERTClassifier
from backend.ml.models.collate import make_collate_fn
from backend.ml.models.dataset import ChunkedFunctionDataset
from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset, make_graphcodebert_collate_fn
from backend.ml.training.trainer import Trainer
from backend.ml.utils.gpu import resolve_device
from backend.ml.utils.seed import set_seed


class _Subset:
    """
    Small view of a dataset, used by --limit-* for smoke and tuning runs.

    Stratified by default. Taking the head of the file, as this used to, is
    only safe if the file happens to be shuffled: PrimeVul-derived splits are
    grouped by project and by paired vulnerable/fixed functions, so a head
    slice can easily come back with almost no positives - or none at all, which
    silently drives pos_weight to 1.0 and makes an "overfit test" prove nothing.

    The selection is seeded, so every trial in a tuning sweep sees exactly the
    same subset and trials stay comparable.
    """

    def __init__(
        self,
        dataset,
        limit: int,
        seed: int = config.SEED,
        stratified: bool = True,
    ):
        import random as _random

        self.dataset = dataset
        self.limit = min(limit, len(dataset))

        targets = list(dataset.targets)

        if not stratified:
            self.indices = list(range(self.limit))
        else:
            positives = [i for i, t in enumerate(targets) if t == 1]
            negatives = [i for i, t in enumerate(targets) if t != 1]

            rng = _random.Random(seed)
            rng.shuffle(positives)
            rng.shuffle(negatives)

            # Preserve the real class ratio, but guarantee at least one of each
            # class whenever the source has one, so the subset is trainable and
            # its validation metrics are defined.
            wanted_positive = round(self.limit * len(positives) / max(1, len(targets)))
            wanted_positive = max(1 if positives else 0, wanted_positive)
            wanted_positive = min(wanted_positive, len(positives), self.limit)

            wanted_negative = self.limit - wanted_positive
            wanted_negative = min(wanted_negative, len(negatives))

            chosen = positives[:wanted_positive] + negatives[:wanted_negative]

            # Top up from whatever is left if one class ran out.
            if len(chosen) < self.limit:
                remaining = [
                    i
                    for i in positives[wanted_positive:] + negatives[wanted_negative:]
                ]
                chosen.extend(remaining[: self.limit - len(chosen)])

            rng.shuffle(chosen)
            self.indices = chosen
            self.limit = len(chosen)

        self.targets = [targets[i] for i in self.indices]
        self.chunk_counts = [dataset.chunk_counts[i] for i in self.indices]

    def __len__(self):
        return self.limit

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def graph_size(self, index):
        return self.dataset.graph_size(self.indices[index])

    def sequence_width(self, index):
        return self.dataset.sequence_width(self.indices[index])

    def class_counts(self):
        positives = sum(self.targets)
        return len(self.targets) - positives, positives

    def pos_weight(self, cap: float | None = None):
        negatives, positives = self.class_counts()

        if not positives or not negatives:
            return 1.0

        return min(negatives / positives, cap or config.MAX_POS_WEIGHT)

    def total_chunks(self):
        return None if None in self.chunk_counts else sum(self.chunk_counts)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--chunked-dir", type=Path)
    parser.add_argument(
        "--train-file",
        type=Path,
        default=None,
        help=(
            "Override the chunked training file, e.g. an undersampled one. "
            "Validation always comes from --chunked-dir so it keeps the real "
            "class balance."
        ),
    )
    parser.add_argument(
        "--dropout", type=float, default=config.CLASSIFIER_DROPOUT
    )
    parser.add_argument("--monitor", default=config.EARLY_STOPPING_MONITOR)
    parser.add_argument(
        "--scheduler",
        default="linear",
        choices=("linear", "cosine", "constant_with_warmup"),
        help=(
            "LR schedule. 'linear' decays to zero over the planned steps, which "
            "cools an underfit model; 'constant_with_warmup' removes the decay."
        ),
    )
    parser.add_argument(
        "--loss",
        default="bce",
        choices=("bce", "focal"),
        help="bce = pos_weight-weighted BCE; focal = down-weight easy examples",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--architecture", "--model-type", choices=("codebert", "graphcodebert", "gatv2", "rgcn", "hybrid")
    )
    parser.add_argument("--graph-dir", type=Path, help="Graph root containing train/ and valid/ shards")
    parser.add_argument("--vocabulary", type=Path, help="Defaults to GRAPH_DIR/node_types.json")
    parser.add_argument(
        "--embedding-cache", type=Path, help="SQLite cache or directory with train.sqlite3 and valid.sqlite3"
    )
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument("--add-reverse", action="store_true")
    parser.add_argument("--max-nodes", type=int, default=4096)
    parser.add_argument("--max-edges", type=int, default=16384)
    parser.add_argument("--hybrid-gnn", choices=("gatv2", "rgcn"), default="gatv2")
    parser.add_argument("--missing-graph", choices=("error", "skip"), default="error")
    parser.add_argument("--model", help="Backbone ID or local path. Defaults to the selected Microsoft encoder.")
    parser.add_argument("--local-files-only", action="store_true", help="Use only local model and tokenizer files")

    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--eval-batch-size", type=int, default=config.EVAL_BATCH_SIZE
    )
    parser.add_argument(
        "--chunk-micro-batch", type=int, default=config.CHUNK_MICRO_BATCH
    )
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--warmup-ratio", type=float, default=config.WARMUP_RATIO)
    parser.add_argument(
        "--grad-accum", type=int, default=config.GRADIENT_ACCUMULATION_STEPS
    )
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--checkpoint-every", type=int, default=config.CHECKPOINT_EVERY
    )
    parser.add_argument("--log-every", type=int, default=config.LOG_EVERY)
    parser.add_argument("--gpu-log-every", type=int, default=config.GPU_LOG_EVERY)
    parser.add_argument(
        "--high-loss-threshold", type=float, default=config.HIGH_LOSS_THRESHOLD
    )
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)

    parser.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help="Override the pos_weight derived from the training split",
    )

    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--bucket-lengths", action="store_true", help="Group hybrid inputs by padded width")
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help=(
            "Opt in to pinned host memory. OFF by default: it has aborted two "
            "long runs on this hardware from inside its own free()."
        ),
    )

    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-valid", type=int, default=0)

    return parser


def parse_training_args(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    # Keep --model usable with existing Hugging Face IDs and custom local paths.
    if args.model in ("codebert", "graphcodebert", "gatv2", "rgcn", "hybrid"):
        if args.architecture and args.architecture != args.model:
            parser.error("conflicting --architecture and --model selections")
        args.architecture, args.model = args.model, None
    if args.architecture is None:
        args.architecture = (
            "graphcodebert" if (args.model or config.MODEL_NAME) == "microsoft/graphcodebert-base" else "codebert"
        )
    graph = args.architecture in ("graphcodebert", "hybrid")
    if args.bucket_lengths and args.architecture != "hybrid":
        parser.error("--bucket-lengths requires --architecture hybrid")
    args.model = args.model or ("microsoft/graphcodebert-base" if graph else config.MODEL_NAME)
    args.chunked_dir = args.chunked_dir or (config.CHUNKED_DIR / "graphcodebert" if graph else config.CHUNKED_DIR)
    args.checkpoint_dir = args.checkpoint_dir or (
        config.CHECKPOINT_DIR / args.architecture if args.architecture != "codebert" else config.CHECKPOINT_DIR
    )
    return args


def main() -> None:
    args = parse_training_args()
    from backend.ml.training.freeze import require_training_allowed
    require_training_allowed()
    graph = args.architecture == "graphcodebert"

    print("=" * 70)
    print(f"CODESENTINEL - {args.architecture.upper()} VULNERABILITY CLASSIFIER TRAINING")
    print("=" * 70)
    print(config.describe(model_name=args.model))
    print(f"Checkpoint directory: {args.checkpoint_dir}")

    set_seed(args.seed)

    device = resolve_device(prefer_cuda=not args.cpu)
    print(f"\nDevice: {device}")

    if device.type == "cpu":
        print(
            "  NOTE: running on CPU. Mixed precision is disabled and training\n"
            "  the full split will be impractically slow - use --limit-train\n"
            "  for a smoke run, or install a CUDA build of torch."
        )

    # ---- data ---------------------------------------------------------
    encoder_options = dict(
        local_files_only=args.local_files_only,
        model_name=args.model,
        dropout=args.dropout,
        gradient_checkpointing=(
            config.USE_GRADIENT_CHECKPOINTING and not args.no_grad_checkpointing
        ),
        chunk_micro_batch=args.chunk_micro_batch,
    )

    graph_budget = None
    if args.architecture in ("gatv2", "rgcn", "hybrid"):
        from backend.ml.training.graph_training import build_graph_training

        if args.graph_dir is None:
            raise ValueError("--graph-dir is required for graph training")
        graph_budget = (args.max_nodes, args.max_edges)
        train_dataset, valid_dataset, collate_fn, model = build_graph_training(args, encoder_options)
    else:
        print("\nLoading chunked datasets...")

        train_file = args.train_file or (
            args.chunked_dir / "primevul_train_chunked.jsonl"
        )
        print(f"  train file: {train_file}")
        valid_file = args.chunked_dir / "primevul_valid_chunked.jsonl"
        for path in (train_file, valid_file):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {args.architecture} input: {path}")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
        if graph:
            train_dataset = GraphCodeBERTDataset(train_file, tokenizer)
            valid_dataset = GraphCodeBERTDataset(valid_file, tokenizer)
            collate_fn = make_graphcodebert_collate_fn(tokenizer)
            classifier = HierarchicalGraphCodeBERTClassifier
        else:
            train_dataset = ChunkedFunctionDataset(train_file)
            valid_dataset = ChunkedFunctionDataset(valid_file)
            if tokenizer.pad_token_id is None:
                raise ValueError(f"{args.model} tokenizer has no pad token id")
            collate_fn = make_collate_fn(tokenizer.pad_token_id)
            classifier = HierarchicalCodeBERTClassifier
        model = classifier(**encoder_options)

    print(f"  train: {len(train_dataset)} functions")
    print(f"  valid: {len(valid_dataset)} functions")

    if args.limit_train:
        train_dataset = _Subset(train_dataset, args.limit_train, seed=args.seed)
        print(f"  train limited to {len(train_dataset)} functions")

    if args.limit_valid:
        valid_dataset = _Subset(valid_dataset, args.limit_valid, seed=args.seed)
        print(f"  valid limited to {len(valid_dataset)} functions")

    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parameters: {parameters:,} ({trainable:,} trainable)")

    # ---- trainer ---------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
        collate_fn=collate_fn,
        device=device,
        pos_weight=args.pos_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum_steps=args.grad_accum,
        use_amp=(config.USE_AMP and not args.no_amp),
        amp_dtype=args.amp_dtype,
        bucket_lengths=args.bucket_lengths,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        gpu_log_every=args.gpu_log_every,
        patience=args.patience,
        seed=args.seed,
        high_loss_threshold=args.high_loss_threshold,
        monitor=args.monitor,
        pin_memory=args.pin_memory,
        scheduler=args.scheduler,
        loss=args.loss,
        focal_gamma=args.focal_gamma,
        graph_budget=graph_budget,
    )

    trainer.maybe_resume(resume=args.resume)

    result = trainer.fit()

    if args.architecture == "codebert":
        print("\nNext step - evaluate the held-out test split:")
        print("  python -m backend.ml.evaluation.test_model")

    return result


if __name__ == "__main__":
    main()
