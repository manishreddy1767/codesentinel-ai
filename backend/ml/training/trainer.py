"""
Training loop for the hierarchical CodeBERT vulnerability classifier.

Responsibilities:
  * AdamW + linear-warmup schedule, gradient clipping, mixed precision
  * BCEWithLogitsLoss with a pos_weight derived from the training split
  * per-epoch validation, configurable early stopping, best-model selection
  * validation-only threshold optimisation
  * periodic checkpointing and exact mid-epoch resume
  * bounded, observable GPU memory
"""

import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.ml import config
from backend.ml.models.collate import batch_to_device, forward_batch
from backend.ml.training import checkpoint as ckpt
from backend.ml.training.freeze import require_training_allowed
from backend.ml.training.gradient_diagnostics import summarize_gradients
from backend.ml.training.metrics import compute_metrics, find_best_threshold
from backend.ml.utils.gpu import memory_report, reset_peak_memory


class _PrefetchedBatches:
    """Overlap one deterministic CPU batch with CUDA execution, preserving order."""
    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        from concurrent.futures import ThreadPoolExecutor

        batches = iter(self.loader)
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(next, batches, None)
            while (batch := future.result()) is not None:
                future = worker.submit(next, batches, None)
                yield batch


class Trainer:
    def __init__(
        self,
        model,
        train_dataset,
        valid_dataset,
        collate_fn,
        device,
        pos_weight: float | None = None,
        epochs: int = config.EPOCHS,
        batch_size: int = config.BATCH_SIZE,
        eval_batch_size: int = config.EVAL_BATCH_SIZE,
        learning_rate: float = config.LEARNING_RATE,
        weight_decay: float = config.WEIGHT_DECAY,
        warmup_ratio: float = config.WARMUP_RATIO,
        max_grad_norm: float = config.MAX_GRAD_NORM,
        grad_accum_steps: int = config.GRADIENT_ACCUMULATION_STEPS,
        use_amp: bool = config.USE_AMP,
        num_workers: int = config.NUM_WORKERS,
        checkpoint_dir: Path = config.CHECKPOINT_DIR,
        checkpoint_every: int = config.CHECKPOINT_EVERY,
        log_every: int = config.LOG_EVERY,
        gpu_log_every: int = config.GPU_LOG_EVERY,
        patience: int = config.EARLY_STOPPING_PATIENCE,
        seed: int = config.SEED,
        high_loss_threshold: float = config.HIGH_LOSS_THRESHOLD,
        monitor: str = config.EARLY_STOPPING_MONITOR,
        min_delta: float = config.EARLY_STOPPING_MIN_DELTA,
        threshold_objective: str = config.THRESHOLD_OBJECTIVE,
        threshold_beta: float = config.THRESHOLD_BETA,
        threshold_min_precision: float = config.THRESHOLD_MIN_PRECISION,
        restore_best: bool = True,
        pin_memory: bool | None = None,
        scheduler: str = "linear",
        loss: str = "bce",
        focal_gamma: float = 2.0,
        graph_budget: tuple[int, int] | None = None,
        amp_dtype: str = "fp16",
        bucket_lengths: bool = False,
    ):
        self.model = model.to(device)
        self.device = device

        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.collate_fn = collate_fn

        self.epochs = epochs
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.max_grad_norm = max_grad_norm
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.num_workers = num_workers

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.checkpoint_dir / "latest_checkpoint.pt"
        self.best_path = self.checkpoint_dir / "best_codebert.pt"

        self.checkpoint_every = checkpoint_every
        self.log_every = log_every
        self.gpu_log_every = gpu_log_every
        self.patience = patience
        self.seed = seed
        self.high_loss_threshold = high_loss_threshold

        if monitor not in ("pr_auc", "f1", "mcc", "roc_auc", "recall_at_fpr_5pct"):
            raise ValueError(f"Unknown early-stopping monitor: {monitor}")

        self.monitor = monitor
        self.min_delta = float(min_delta)
        self.threshold_objective = threshold_objective
        self.threshold_beta = threshold_beta
        self.threshold_min_precision = threshold_min_precision
        self.restore_best = restore_best

        if scheduler not in ("linear", "cosine", "constant_with_warmup"):
            raise ValueError(f"Unknown scheduler: {scheduler}")

        self.scheduler_name = scheduler
        self.loss_name = loss
        self.focal_gamma = focal_gamma

        # Pinned (page-locked) host memory speeds host->device copies, but it
        # is a scarce OS resource and PyTorch's host caching allocator does not
        # reliably release it. On this project's hardware it has now aborted
        # two separate long runs from inside its own free(), as an unhandled
        # C++ exception rather than a catchable Python error:
        #
        #   tuning sweep, trial 3  -> "Exception in pinned allocator free()"
        #   final training, batch 2500 -> CUBLAS_STATUS_EXECUTION_FAILED,
        #                                 then the same allocator abort
        #
        # A crash that destroys hours of training is far more expensive than
        # the small transfer speedup, so it defaults OFF here and is opt-in.
        # The bottleneck in this pipeline is encoder compute, not H2D copies:
        # a batch of 8 functions moves ~14 chunks of int64 ids, which is tiny.
        self.pin_memory = False if pin_memory is None else bool(pin_memory)

        # AMP only makes sense on CUDA; on CPU it is disabled outright so the
        # same code path runs unchanged on a laptop.
        self.use_amp = bool(use_amp and device.type == "cuda")
        if amp_dtype not in ("fp16", "bf16"):
            raise ValueError("expected fp16 or bf16")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
        if self.use_amp and amp_dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("BF16 requires native CUDA support")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and amp_dtype == "fp16")
        if bucket_lengths and graph_budget is None:
            raise ValueError("length bucketing requires hybrid graph batches")
        self.bucket_lengths = bucket_lengths

        # --- imbalance handling -------------------------------------------
        if pos_weight is None:
            pos_weight = train_dataset.pos_weight()

        self.pos_weight_value = float(pos_weight)

        # reduction="none" so per-sample losses are available for the
        # high-loss diagnostics; the mean is taken explicitly below.
        from backend.ml.training.losses import build_criterion

        self.criterion = build_criterion(
            self.loss_name,
            pos_weight=self.pos_weight_value,
            device=device,
            focal_gamma=self.focal_gamma,
            reduction="none",
        )

        # --- sampler / loaders --------------------------------------------
        self.graph_budget = graph_budget
        self.graph_plan = None
        if graph_budget is None:
            self.train_sampler = ckpt.ResumableSampler(train_dataset, seed=seed, shuffle=True)
            counts = [math.ceil(len(train_dataset) / batch_size)] * max(epochs, 1)
        else:
            self.graph_plan = (graph_budget, batch_size, seed, self.grad_accum_steps, len(train_dataset))
            if bucket_lengths:
                self.graph_plan += ("bucket_lengths",)
            self.train_sampler = self._graph_sampler(train_dataset, batch_size, shuffle=True)
            # Shuffle changes packing, so scheduler length must cover each epoch separately.
            counts = []
            for epoch in range(max(epochs, 1)):
                self.train_sampler.set_epoch(epoch)
                counts.append(len(self.train_sampler))
            self.train_sampler.set_epoch(0)
        self.steps_per_epoch = counts[0]
        self.optimizer_steps_per_epoch = math.ceil(counts[0] / self.grad_accum_steps)
        self.total_optimizer_steps = sum(math.ceil(n / self.grad_accum_steps) for n in counts)

        self.optimizer = self._build_optimizer(learning_rate, weight_decay)
        self.scheduler = self._build_scheduler(warmup_ratio)

        # --- run state ------------------------------------------------------
        self.start_epoch = 0
        self.start_batch = 0
        self.global_step = 0
        self.best_score = -1.0
        self.best_validation_ap = -1.0
        self.best_epoch = -1
        self.best_threshold = config.DEFAULT_THRESHOLD
        self.epochs_without_improvement = 0
        self.history = []
        self._partial_epoch = {}
        self.last_eval_bce = {}
        self.save_valid_predictions = os.environ.get("CODESENTINEL_SAVE_VALID_PREDICTIONS") == "1"

        # OOM resilience counters, surfaced in the epoch summary so a run that
        # quietly dropped batches cannot be mistaken for a clean one.
        self.oom_retries = 0
        self.skipped_batches = 0
        self.amp_skips = 0
        self.max_unclipped_norm = 0.0
        self.clipped_updates = 0

    @property
    def best_f1(self) -> float:
        """
        Backwards-compatible alias for ``best_score``.

        Early stopping is no longer necessarily driven by F1 (``monitor``
        defaults to PR-AUC), but the attribute name, the checkpoint key and
        the ``fit()`` result key are all long-lived contracts, so the alias
        stays. Read ``monitor`` to learn which metric the number actually is.
        """

        return self.best_score

    @best_f1.setter
    def best_f1(self, value: float) -> None:
        self.best_score = value

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _build_optimizer(self, learning_rate: float, weight_decay: float):
        # Biases and LayerNorm weights are conventionally excluded from decay.
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")

        decay_params = []
        no_decay_params = []

        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue

            if any(token in name for token in no_decay):
                no_decay_params.append(parameter)
            else:
                decay_params.append(parameter)

        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )

    def _build_scheduler(self, warmup_ratio: float):
        """
        Learning-rate schedule.

        "linear" (the original default) warms up then decays to zero over the
        planned number of steps. That is the standard transformer recipe, but it
        assumes the run is long enough to converge: it anneals the learning rate
        regardless of whether the loss is still falling.

        On this task the training loss was measured flat across an epoch
        boundary (2.1383 -> ~2.08) while the schedule had already decayed the
        rate from 1.83e-05 to 1.08e-05 - i.e. the model was being cooled down
        while still underfitting. "constant_with_warmup" removes the decay so a
        stalled run is not additionally starved, and "cosine" decays more gently
        than linear. Which is best is an empirical question for the tuner.
        """

        from transformers import (
            get_constant_schedule_with_warmup,
            get_cosine_schedule_with_warmup,
            get_linear_schedule_with_warmup,
        )

        total_steps = max(1, self.total_optimizer_steps)
        warmup_steps = int(total_steps * warmup_ratio)

        if self.scheduler_name == "constant_with_warmup":
            return get_constant_schedule_with_warmup(
                self.optimizer, num_warmup_steps=warmup_steps
            )

        builder = (
            get_cosine_schedule_with_warmup
            if self.scheduler_name == "cosine"
            else get_linear_schedule_with_warmup
        )

        return builder(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    def _graph_sampler(self, dataset, batch_size, shuffle=False):
        from backend.ml.graphs.batching import GraphBudgetBatchSampler

        nodes, edges = self.graph_budget
        window = batch_size * self.grad_accum_steps if shuffle else 128
        return GraphBudgetBatchSampler(dataset, max_nodes=nodes, max_edges=edges,
                                       bucket_size=window if self.bucket_lengths else None,
                                       max_graphs=batch_size, shuffle=shuffle, seed=self.seed)

    def _graph_loader(self, dataset, batches, epoch=0):
        loader = DataLoader(
            dataset, batch_sampler=batches, collate_fn=self.collate_fn,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            generator=torch.Generator().manual_seed(self.seed + epoch),
        )
        if not self.num_workers and os.getenv("CODESENTINEL_PREFETCH_ONE") == "1":
            return _PrefetchedBatches(loader)
        return loader

    def _train_loader(self, epoch: int, skip_batches: int = 0):
        self.train_sampler.set_epoch(epoch)
        if self.graph_budget is not None:
            batches = list(self.train_sampler)
            self.steps_per_epoch = len(batches)
            if not 0 <= skip_batches <= len(batches):
                raise ValueError("invalid graph checkpoint batch offset")
            return self._graph_loader(self.train_dataset, batches[skip_batches:], epoch)
        self.train_sampler.set_skip(skip_batches * self.batch_size)

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=self.train_sampler,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def _eval_loader(self, dataset):
        if self.graph_budget is not None:
            return self._graph_loader(dataset, self._graph_sampler(dataset, self.eval_batch_size))
        # No shuffling, no resampling: evaluation sees the split as-is.
        return DataLoader(
            dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def _to_device(self, batch: dict) -> dict:
        return batch_to_device(batch, self.device)

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    def maybe_resume(self, resume: bool = True) -> bool:
        """
        Restore full training state from the latest checkpoint.

        Returns True only if state was genuinely restored. When it returns
        False the run really is starting from scratch.
        """

        if not resume or not self.latest_path.exists():
            print("No checkpoint restored - starting from scratch.")
            return False

        payload = ckpt.load_checkpoint(
            self.latest_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
        )

        if payload.get("extra", {}).get("graph_plan") != self.graph_plan:
            raise ValueError("checkpoint graph batching settings changed")
        self.start_epoch = payload.get("epoch", 0)
        self.start_batch = payload.get("batch_in_epoch", 0)
        self.global_step = payload.get("global_step", 0)
        self.amp_skips = payload.get("extra", {}).get("amp_skips", 0)
        self.monitor, self.best_score = ckpt.monitored_score(payload, default=-1.0)
        self.best_validation_ap = payload.get("extra", {}).get("best_validation_ap", -1.0)
        self.history = payload.get("extra", {}).get("history", [])
        self._partial_epoch = payload.get("extra", {}).get("partial_epoch", {})
        self.best_threshold = payload.get("best_threshold", config.DEFAULT_THRESHOLD)
        self.epochs_without_improvement = payload.get(
            "epochs_without_improvement", 0
        )
        self.best_epoch = payload.get("extra", {}).get("best_epoch", -1)

        # ResumableSampler already makes the data order exact; this restores the
        # dropout/init RNG stream so the resumed run continues the same
        # trajectory rather than a merely statistically-similar one.
        rng_restored = ckpt.restore_rng_state(payload.get("rng_state"))

        print("RESUMED from checkpoint:")
        print(
            f"  RNG state: {'restored' if rng_restored else 'ABSENT (pre-RNG checkpoint)'}"
        )
        print("  " + ckpt.describe_checkpoint(payload))
        print(
            f"  Skipping the first {self.start_batch} batches of epoch "
            f"{self.start_epoch + 1} using the (seed, epoch) permutation."
        )

        return True

    def _save_latest(self, epoch: int, batch_in_epoch: int) -> None:
        ckpt.save_checkpoint(
            self.latest_path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            global_step=self.global_step,
            batch_in_epoch=batch_in_epoch,
            best_f1=self.best_score,
            best_threshold=self.best_threshold,
            epochs_without_improvement=self.epochs_without_improvement,
            # Carried on the latest checkpoint too, not just the best one, so a
            # resumed run can still report which epoch the incumbent came from.
            extra={
                "graph_plan": self.graph_plan,
                "amp_skips": self.amp_skips,
                "best_validation_ap": self.best_validation_ap,
                "history": self.history,
                "partial_epoch": self._partial_epoch if batch_in_epoch else {},
                "monitor": self.monitor,
                "best_score": self.best_score,
                "best_epoch": self.best_epoch,
            },
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _report_high_loss(
        self,
        epoch: int,
        batch_index: int,
        per_sample_loss: torch.Tensor,
        logits: torch.Tensor,
        targets: torch.Tensor,
        num_chunks: torch.Tensor,
    ) -> None:
        """
        Print details for samples whose loss exceeds the threshold.

        Purely informational. A confidently wrong prediction *should* have a
        high loss, so this never stops or alters training.
        """

        offenders = (per_sample_loss > self.high_loss_threshold).nonzero()

        if offenders.numel() == 0:
            return

        offenders = offenders.flatten()[: config.HIGH_LOSS_MAX_REPORTS]

        probabilities = torch.sigmoid(logits.detach().float())

        print(
            f"  [high-loss] epoch {epoch + 1} batch {batch_index} "
            f"({offenders.numel()} sample(s) over {self.high_loss_threshold})",
            flush=True,
        )

        for position in offenders.tolist():
            print(
                f"    label={int(targets[position].item())}"
                f"  p(vuln)={probabilities[position].item():.4f}"
                f"  logit={logits[position].item():+.4f}"
                f"  loss={per_sample_loss[position].item():.4f}"
                f"  chunks={int(num_chunks[position].item())}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Train / evaluate
    # ------------------------------------------------------------------

    def _forward_with_oom_retry(self, batch, targets, batch_size):
        """
        Forward + loss, retrying at a smaller chunk micro-batch after an OOM.

        Returns ``(logits, per_sample_loss, loss)``, or None if every attempt
        ran out of memory and the batch has to be skipped.

        Only the micro-batch is reduced. Reducing the *batch* would silently
        change the effective batch size mid-epoch, and dropping chunks would
        silently change the input the label refers to.
        """

        original_micro_batch = getattr(self.model, "chunk_micro_batch", None)
        attempts = [original_micro_batch]

        if original_micro_batch:
            attempts += [
                m for m in (original_micro_batch // 2, original_micro_batch // 4, 1)
                if m >= 1 and m < original_micro_batch
            ]

        for attempt, micro_batch in enumerate(dict.fromkeys(attempts)):
            try:
                if micro_batch is not None:
                    self.model.chunk_micro_batch = micro_batch

                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                    logits = forward_batch(self.model, batch, batch_size)

                    # The contract the whole pipeline depends on.
                    assert logits.shape == targets.shape, (
                        f"logits {tuple(logits.shape)} != targets "
                        f"{tuple(targets.shape)}"
                    )

                    per_sample_loss = self.criterion(logits, targets)
                    loss = per_sample_loss.mean()

                if attempt:
                    self.oom_retries += 1
                    print(
                        f"  [oom] recovered at chunk_micro_batch={micro_batch} "
                        f"({int(batch['num_chunks'].sum())} chunks)",
                        flush=True,
                    )

                return logits, per_sample_loss, loss

            except torch.cuda.OutOfMemoryError:
                # Forward retries must preserve gradients from earlier microbatches.
                torch.cuda.empty_cache()
                continue
            finally:
                if original_micro_batch is not None:
                    self.model.chunk_micro_batch = original_micro_batch

        print(
            f"  [oom] SKIPPING a batch of {int(batch['num_chunks'].sum())} chunks: "
            f"out of memory even at chunk_micro_batch=1",
            flush=True,
        )
        torch.cuda.empty_cache()

        return None

    def _finish_window(self, nominal: int, actual: int) -> bool:
        if nominal != actual:
            # Correct before unscale so GradScaler also checks the correction.
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(nominal / actual)
        return self._optimizer_step()

    def _optimizer_step(self) -> bool:
        """Advance the schedule only when GradScaler actually ran AdamW."""
        self.scaler.unscale_(self.optimizer)
        params = [p for p in self.model.parameters() if p.grad is not None]
        if not params:
            raise RuntimeError("No gradients for optimizer update")
        norm = torch.nn.utils.get_total_norm([p.grad for p in params])
        value = norm.item()
        self._step_norm = value
        if math.isfinite(value):
            self.max_unclipped_norm = max(self.max_unclipped_norm, value)
            self.clipped_updates += int(value > self.max_grad_norm)
            torch.nn.utils.clip_grads_with_norm_(params, self.max_grad_norm, norm)
        else:
            # GradScaler detects invalid elements at unscale, but cannot detect
            # overflow in the norm reduction over otherwise finite gradients.
            if not self.scaler.is_enabled() or all(torch.isfinite(p.grad).all() for p in params):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite gradient norm ({value}) before optimizer step")
            # Let GradScaler skip and back off without clipping infs into NaNs.
        before = self.scaler.get_scale()
        self._step_scale = before
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        after = self.scaler.get_scale()
        # AdamW returns None on success too. Scale growth is a successful step.
        if after < before:
            self.amp_skips += 1
            print(f"  [amp] skipped update, grad norm {value:g}, scale {before:g} -> {after:g}", flush=True)
            return False
        self.scheduler.step()
        self.global_step += 1
        return True

    def train_epoch(self, epoch: int, skip_batches: int = 0) -> dict:
        require_training_allowed(self.checkpoint_dir)
        self.model.train()
        reset_peak_memory()

        loader = self._train_loader(epoch, skip_batches)

        previous = self._partial_epoch if skip_batches else {}
        running_loss = previous.get("loss_sum", 0.0)
        seen_batches = previous.get("batches", 0)
        seen_functions = previous.get("functions", 0)
        windows = previous.get("windows", [])
        pending = 0
        contributions = []
        nominal = self.batch_size * self.grad_accum_steps
        initial_step = previous.get("initial_step", self.global_step)
        initial_skips = previous.get("initial_skips", self.amp_skips)
        self.max_unclipped_norm = previous.get("max_norm", 0.0)
        self.clipped_updates = previous.get("clipped", 0)
        started = time.time()

        def finish_window():
            updated = self._finish_window(nominal, pending)
            if updated:
                # Undo the backward loss scale and nominal batch divisor. The hook
                # runs before short-window correction, even on the last batch.
                positives, neg, pos = torch.stack(contributions).sum(dim=0).tolist()
                factor = nominal / self._step_scale
                windows.append((self._step_norm, pending - int(positives), int(positives),
                                neg * factor, pos * factor))
            contributions.clear()
            return updated

        self.optimizer.zero_grad(set_to_none=True)

        for offset, batch in enumerate(loader):
            batch_index = skip_batches + offset
            boundary = ((batch_index + 1) % self.grad_accum_steps == 0
                        or offset + 1 == len(loader))

            batch = self._to_device(batch)
            targets = batch["targets"]
            batch_size = targets.size(0)

            # A batch whose functions happen to all sit near the chunk cap can
            # be several times the average size. On a small card that single
            # batch can OOM and destroy a multi-hour run, so it is retried with
            # a smaller chunk micro-batch before being given up on. Skipping is
            # the last resort and is counted, never silent.
            outcome = self._forward_with_oom_retry(batch, targets, batch_size)

            if outcome is None:
                self.skipped_batches += 1
                if boundary and pending:
                    finish_window()
                    pending = 0
                continue

            logits, per_sample_loss, loss = outcome
            loss_value = loss.item()

            # Only genuinely unrecoverable numerics abort the run.
            if not math.isfinite(loss_value):
                raise RuntimeError(
                    f"Non-finite loss ({loss_value}) at epoch {epoch + 1} "
                    f"batch {batch_index}. Aborting."
                )

            if self.high_loss_threshold > 0:
                self._report_high_loss(
                    epoch,
                    batch_index,
                    per_sample_loss.detach(),
                    logits.detach(),
                    targets,
                    batch["num_chunks"],
                )

            # Keep the usual AMP magnitude on full batches. Correct for short
            # windows and variable graph packing once the actual count is known.
            def observe(grad, labels=targets):
                # Observe the actual weighted BCE or focal derivative without
                # another backward pass or retaining an autograd graph.
                magnitude = grad.detach().float().abs()
                contributions.append(torch.stack((labels.sum(), (magnitude * (1 - labels)).sum(),
                                                  (magnitude * labels).sum())))

            with logits.register_hook(observe):
                self.scaler.scale(loss * (batch_size / nominal)).backward()
            pending += batch_size
            updated = boundary and finish_window()
            if boundary:
                pending = 0

            # Accumulate the float, not the tensor: keeping the tensor would
            # retain its autograd graph and leak memory across the epoch.
            running_loss += loss_value * batch_size
            seen_functions += batch_size
            seen_batches += 1

            if self.log_every and batch_index % self.log_every == 0:
                average = running_loss / seen_functions
                learning_rate = self.scheduler.get_last_lr()[0]
                print(
                    f"  epoch {epoch + 1} | batch {batch_index}/{self.steps_per_epoch}"
                    f" | loss {loss_value:.4f} | avg {average:.4f}"
                    f" | lr {learning_rate:.2e}"
                    f" | chunks {int(batch['num_chunks'].sum())}",
                    flush=True,
                )

            if self.gpu_log_every and batch_index % self.gpu_log_every == 0:
                print("  " + memory_report(), flush=True)

            if (
                self.checkpoint_every
                and updated
                and self.global_step % self.checkpoint_every == 0
            ):
                self._partial_epoch = {
                    "windows": windows, "initial_step": initial_step, "initial_skips": initial_skips,
                    "loss_sum": running_loss, "batches": seen_batches, "functions": seen_functions,
                    "seconds": previous.get("seconds", 0.0) + time.time() - started,
                    "max_norm": self.max_unclipped_norm, "clipped": self.clipped_updates,
                }
                self._save_latest(epoch, batch_index + 1)
                print(
                    f"  checkpoint saved at epoch {epoch + 1} batch {batch_index}",
                    flush=True,
                )

        elapsed = previous.get("seconds", 0.0) + time.time() - started
        self._partial_epoch = {}

        return {
            "loss": running_loss / max(1, seen_functions),
            "batches": seen_batches,
            "seconds": elapsed,
            "oom_retries": self.oom_retries,
            "skipped_batches": self.skipped_batches,
            "optimizer_updates": self.global_step - initial_step,
            "amp_skips": self.amp_skips - initial_skips,
            "loss_scale": self.scaler.get_scale(),
            "max_unclipped_norm": self.max_unclipped_norm,
            "clipped_updates": self.clipped_updates,
            "gradient_diagnostics": summarize_gradients(windows, self.max_grad_norm),
        }

    @torch.no_grad()
    def evaluate(self, dataset, name: str = "valid") -> tuple:
        """
        Run inference over a dataset and return ``(probabilities, targets)``.

        Strictly read-only: eval mode, no grad, no resampling, no augmentation.
        """

        self.model.eval()

        loader = self._eval_loader(dataset)

        all_probabilities = []
        all_targets = []
        export = self.save_valid_predictions and name == "valid" and dataset is self.valid_dataset
        if export:
            self._validation_rows = {}
        bce_sums = torch.zeros(2, dtype=torch.float64, device=self.device)

        for batch in loader:
            batch = self._to_device(batch)
            batch_size = batch["targets"].size(0)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                logits = forward_batch(self.model, batch, batch_size)

            # float() before sigmoid so fp16 autocast cannot saturate the
            # probabilities used for AUC and threshold search.
            probabilities = torch.sigmoid(logits.float())
            if export:
                if batch["split"] != "valid":
                    raise ValueError("Unexpected split in validation export")
                for key, label, value, prob in zip(batch["function_ids"], batch["targets"].tolist(),
                                                   logits.float().tolist(), probabilities.tolist(), strict=True):
                    if key in self._validation_rows or not math.isfinite(value):
                        raise ValueError("Duplicate validation ID or invalid logit")
                    self._validation_rows[key] = (int(label), value, prob)
            labels = batch["targets"].float()
            terms = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), labels, reduction="none"
            )
            bce_sums[0] += terms.sum(dtype=torch.float64)
            bce_sums[1] += (terms * labels).sum(dtype=torch.float64)

            all_probabilities.append(probabilities.detach().cpu().numpy())
            all_targets.append(batch["targets"].detach().cpu().numpy())

        probabilities = np.concatenate(all_probabilities)
        targets = np.concatenate(all_targets).astype(np.int64)
        total, positive = bce_sums.tolist()
        if not math.isfinite(total):
            raise RuntimeError("Non-finite evaluation BCE")
        self.last_eval_bce = {
            "bce": total / len(targets),
            "weighted_bce": (total + (self.pos_weight_value - 1) * positive) / len(targets),
        }

        return probabilities, targets

    def _write_validation_predictions(self, epoch):
        dataset = self.valid_dataset
        if len(self._validation_rows) != len(dataset):
            raise ValueError("Incomplete validation export")
        path = self.checkpoint_dir / f"validation_epoch_{epoch:02d}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["function_id", "split", "label", "logit", "probability"])
            for key, target in zip(dataset.ids, dataset.targets, strict=True):
                label, value, prob = self._validation_rows[key]
                if label != target:
                    raise ValueError("Validation label mismatch")
                writer.writerow([key, "valid", label, value, prob])
        tmp.replace(path)
        self._validation_rows.clear()

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def _improved(self, score, ap):
        if self.monitor == "recall_at_fpr_5pct":
            if not math.isfinite(ap):
                raise RuntimeError("Non-finite validation PR-AUC")
            return (score, ap) > (self.best_score, self.best_validation_ap)
        return score > self.best_score + self.min_delta

    def fit(self) -> dict:
        require_training_allowed(self.checkpoint_dir)
        print("\n" + "=" * 70)
        print("TRAINING")
        print("=" * 70)

        negatives, positives = self.train_dataset.class_counts()
        print(f"  train functions     : {len(self.train_dataset)}")
        total_chunks = self.train_dataset.total_chunks()
        print(f"  train chunks        : {total_chunks if total_chunks is not None else 'computed on demand'}")
        print(f"  train vulnerable    : {positives}")
        print(f"  train benign        : {negatives}")
        print(f"  pos_weight          : {self.pos_weight_value:.4f}")
        print(f"  valid functions     : {len(self.valid_dataset)}")
        print(f"  device              : {self.device}")
        print(f"  mixed precision     : {self.amp_dtype if self.use_amp else 'off'}")
        print(f"  loss                : {self.loss_name}"
              + (f" (gamma={self.focal_gamma})" if self.loss_name == "focal" else ""))
        print(f"  lr schedule         : {self.scheduler_name}")
        print(f"  batches/epoch       : {self.steps_per_epoch}")
        print("  " + memory_report())

        for epoch in range(self.start_epoch, self.epochs):
            if self.epochs_without_improvement >= self.patience > 0:
                break
            skip = self.start_batch if epoch == self.start_epoch else 0

            print("\n" + "-" * 70)
            print(f"EPOCH {epoch + 1}/{self.epochs}")
            print("-" * 70)

            stats = self.train_epoch(epoch, skip_batches=skip)
            norms = stats["gradient_diagnostics"]["pre_clip_norm"]
            if norms["updates"]:
                print(f"  pre-clip norm p50={norms['p50']:.3f} p95={norms['p95']:.3f} "
                      f"p99={norms['p99']:.3f} clipped={norms['clip_fraction']:.1%}")

            print(
                f"\n  train loss: {stats['loss']:.4f}"
                f"  ({stats['batches']} batches in {stats['seconds']:.1f}s)"
            )
            print("  " + memory_report())

            # ---- validation ------------------------------------------------
            probabilities, targets = self.evaluate(self.valid_dataset, "valid")
            if self.save_valid_predictions:
                self._write_validation_predictions(epoch + 1)
            print(f"  validation BCE {self.last_eval_bce['bce']:.6f}, "
                  f"weighted BCE {self.last_eval_bce['weighted_bce']:.6f}")
            validation_bce = {f"valid_{k}": v for k, v in self.last_eval_bce.items()}

            default_metrics = compute_metrics(
                probabilities, targets, config.DEFAULT_THRESHOLD
            )
            print("\n" + default_metrics.format("VALIDATION @ threshold 0.5"))

            tuned_threshold, tuned_metrics, _ = find_best_threshold(
                probabilities,
                targets,
                objective=self.threshold_objective,
                beta=self.threshold_beta,
                min_precision=self.threshold_min_precision,
            )
            print(
                "\n"
                + tuned_metrics.format(
                    f"VALIDATION @ tuned threshold {tuned_threshold:.3f}"
                    f" (objective={self.threshold_objective})"
                )
            )

            # The monitored score is read off the threshold-tuned metrics, but
            # for pr_auc/roc_auc it is threshold-free, so the tuning cannot
            # influence it.
            score = getattr(tuned_metrics, self.monitor)

            if not math.isfinite(score):
                # A single-class validation split makes the AUCs NaN, and NaN
                # loses every comparison, so early stopping would silently fire
                # on epoch one. Fail loudly instead.
                raise RuntimeError(
                    f"Validation {self.monitor} is {score}. This usually means "
                    f"the validation split contains a single class. Early "
                    f"stopping cannot proceed."
                )

            self.history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": stats["loss"],
                    **validation_bce,
                    "gradient_diagnostics": stats["gradient_diagnostics"],
                    "train_seconds": stats["seconds"],
                    "global_step": self.global_step,
                    "peak_cuda_mib": torch.cuda.max_memory_allocated(self.device) / 2**20
                    if self.device.type == "cuda"
                    else 0,
                    "reserved_cuda_mib": torch.cuda.max_memory_reserved(self.device) / 2**20
                    if self.device.type == "cuda"
                    else 0,
                    "oom_retries_total": stats["oom_retries"],
                    "skipped_batches_total": stats["skipped_batches"],
                    "optimizer_updates": stats["optimizer_updates"],
                    "amp_skips": stats["amp_skips"],
                    "loss_scale": stats["loss_scale"],
                    "max_unclipped_norm": stats["max_unclipped_norm"],
                    "clipped_updates": stats["clipped_updates"],
                    "monitor": self.monitor,
                    "monitor_score": float(score),
                    "valid_f1_at_0.5": default_metrics.f1,
                    "valid_f1_tuned": tuned_metrics.f1,
                    "valid_pr_auc": tuned_metrics.pr_auc,
                    "valid_roc_auc": tuned_metrics.roc_auc,
                    "valid_precision": tuned_metrics.precision,
                    "valid_recall": tuned_metrics.recall,
                    "valid_f2": tuned_metrics.f2,
                    "valid_recall_at_fpr_1pct": tuned_metrics.recall_at_fpr_1pct,
                    "valid_recall_at_fpr_5pct": tuned_metrics.recall_at_fpr_5pct,
                    "valid_recall_at_fpr_10pct": tuned_metrics.recall_at_fpr_10pct,
                    "valid_brier": tuned_metrics.brier,
                    "tuned_threshold": tuned_threshold,
                }
            )

            # ---- best model selection / early stopping ---------------------
            # min_delta: an epoch has to beat the incumbent by a real margin,
            # otherwise float noise keeps resetting the patience counter.
            improved = self._improved(score, tuned_metrics.pr_auc)

            if improved:
                self.best_score = float(score)
                self.best_validation_ap = float(tuned_metrics.pr_auc)
                self.best_threshold = tuned_threshold
                self.best_epoch = epoch + 1
                self.epochs_without_improvement = 0

                ckpt.save_checkpoint(
                    self.best_path,
                    self.model,
                    epoch=epoch,
                    global_step=self.global_step,
                    best_f1=self.best_score,
                    best_threshold=self.best_threshold,
                    metrics={**tuned_metrics.to_dict(), **validation_bce},
                    extra={
                        "pos_weight": self.pos_weight_value,
                        "monitor": self.monitor,
                        "best_score": self.best_score,
                        "best_validation_ap": self.best_validation_ap,
                        "best_epoch": self.best_epoch,
                        "threshold_objective": self.threshold_objective,
                    },
                )
                print(
                    f"\n  NEW BEST validation {self.monitor} {self.best_score:.4f} "
                    f"(threshold {self.best_threshold:.3f}) -> {self.best_path}"
                )
            else:
                self.epochs_without_improvement += 1
                print(
                    f"\n  No improvement in {self.monitor} "
                    f"({score:.4f} <= {self.best_score:.4f} + {self.min_delta:g}). "
                    f"Patience {self.epochs_without_improvement}/{self.patience}"
                )

            # batch_in_epoch=0 marks the epoch as finished, so a resume from
            # here starts cleanly at the next epoch.
            self._save_latest(epoch + 1, 0)
            self._write_history({"history": self.history})
            self.start_batch = 0
            if os.getenv("CODESENTINEL_PAUSE_AFTER_EPOCH") == str(epoch + 1):
                print(f"Requested pause after epoch {epoch + 1}. Recovery checkpoint saved.")
                break

            if self.epochs_without_improvement >= self.patience:
                print(
                    f"\nEARLY STOPPING: no validation {self.monitor} improvement "
                    f"above {self.min_delta:g} for {self.patience} epoch(s). "
                    f"Best was {self.best_score:.4f} at epoch {self.best_epoch}."
                )
                break

        # ---- restore the best weights --------------------------------------
        # Without this, self.model still holds the LAST epoch's weights. After
        # early stopping those are by definition worse than the best epoch's,
        # so any caller that evaluated the live model - rather than reloading
        # best_codebert.pt by hand - was measuring the wrong thing.
        restored = False

        if self.restore_best and self.best_path.exists():
            ckpt.load_checkpoint(
                self.best_path, model=self.model, map_location=self.device
            )
            self.model.to(self.device)
            restored = True

        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"  monitored metric   : {self.monitor}")
        print(f"  best validation {self.monitor}: {self.best_score:.4f} (epoch {self.best_epoch})")
        print(f"  selected threshold : {self.best_threshold:.4f}")
        print(f"  best checkpoint    : {self.best_path}")
        print(
            f"  in-memory weights  : "
            f"{'restored to best epoch' if restored else 'LAST epoch (not restored)'}"
        )

        result = {
            f"best_{self.monitor}": self.best_score,
            "best_score": self.best_score,
            "monitor": self.monitor,
            "best_epoch": self.best_epoch,
            "best_threshold": self.best_threshold,
            "threshold_objective": self.threshold_objective,
            "restored_best_weights": restored,
            "history": self.history,
            "best_checkpoint": str(self.best_path),
        }

        self._write_history(result)

        return result

    def _write_history(self, result: dict) -> None:
        """Persist per-epoch history next to the checkpoints, for the report."""

        import json

        path = self.checkpoint_dir / "training_history.json"

        payload = {
            "monitor": self.monitor,
            "min_delta": self.min_delta,
            "patience": self.patience,
            "best_validation_ap": self.best_validation_ap,
            "threshold_objective": self.threshold_objective,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_threshold": self.best_threshold,
            "pos_weight": self.pos_weight_value,
            "epochs_requested": self.epochs,
            "history": result["history"],
        }

        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError as error:
            # Losing the history file must never destroy a finished training run.
            print(f"  WARNING: could not write {path}: {error}")
