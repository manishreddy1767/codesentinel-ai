"""
Hybrid R-GCN V2 scores for the analysis API with explicit legacy CodeBERT support.

The trained classifier (backend/ml) predicts, per *function*, whether that
function is vulnerable. This module makes that prediction available to the
API without letting it change anything else:

* It is **additive**. The result is returned as a separate `ml_prediction`
  section. It does not create findings and does not move the rule-based
  security score. Model scores are review signals.
* It is **optional**. If torch/transformers are not installed, the
  checkpoint or decision policy is missing, or loading fails, the section
  says so (`available: false` with a reason) and the analysis still
  succeeds.
* Only C/C++ languages covered by the validated checkpoint are scored.
* The model and policy are bound by SHA-256 and selected on validation only.

The model is loaded once, lazily, on the first request that needs it, on the
device in `settings.ml_device`. Hybrid automatically falls back to CPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from app.config import settings
from app.language_registry import LANGUAGES, PRIMEVUL_LANGUAGES, ml_eligible, ml_supported, normalize_language

logger = logging.getLogger("codesentinel.ml")

# Original PrimeVul checkpoint recorded in reports/FINAL_EVALUATION.md.
_PRIMEVUL_SHA256_PREFIX = "0ebdf922d637a3bc"


# ----------------------------------------------------------------------
# Function extraction
# ----------------------------------------------------------------------


@dataclass
class CodeUnit:
    """One scored unit: a function, or the whole snippet if it has none."""

    name: str | None
    start_line: int
    end_line: int
    code: str


def _function_name(node, source: bytes) -> str | None:
    """Walk declarator fields down to the identifier, as C/C++ nest them."""

    name = node.child_by_field_name("name")
    if name is not None:
        return source[name.start_byte:name.end_byte].decode("utf-8")
    declarator = node.child_by_field_name("declarator")

    for _ in range(16):
        if declarator is None:
            return None

        if declarator.type in (
            "identifier",
            "field_identifier",
            "qualified_identifier",
            "destructor_name",
            "operator_name",
        ):
            return source[declarator.start_byte:declarator.end_byte].decode(
                "utf-8", errors="replace"
            )

        inner = declarator.child_by_field_name("declarator")

        if inner is None:
            # reference_declarator / pointer forms without a `declarator`
            # field: take the first named child instead.
            inner = next(
                (child for child in declarator.named_children), None
            )

        declarator = inner

    return None


def extract_functions(code: str, language: str) -> list[CodeUnit]:
    """Return each function definition in `code`.

    Nested definitions (C++ lambdas aside, which are not `function_definition`
    nodes) are not descended into: a method inside a class body is found, a
    function inside a function is scored as part of its parent. If the code
    has no function at all - a bare statement pasted into the box - the whole
    snippet is returned as a single unit so it can still be scored.
    """

    from app.services.parser_service import get_parser

    language = normalize_language(language)
    parser = get_parser(language, code)
    spec = LANGUAGES[language]
    source = code.encode("utf-8")

    units: list[CodeUnit] = []

    if parser is not None:
        tree = parser.parse(source)
        stack = [tree.root_node]

        while stack:
            node = stack.pop()

            if spec.is_graph_function(node):
                owner = node.parent if node.type not in spec.function_nodes else node
                units.append(
                    CodeUnit(
                        name=_function_name(owner, source),
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        code=source[node.start_byte:node.end_byte].decode(
                            "utf-8", errors="replace"
                        ),
                    )
                )
                continue

            stack.extend(reversed(node.children))

    if not units:
        lines = code.count("\n") + 1
        units.append(CodeUnit(name=None, start_line=1, end_line=lines, code=code))

    units.sort(key=lambda unit: unit.start_line)
    return units


# ----------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------


# predict(list_of_function_sources) -> list of raw probabilities in [0, 1].
# Legacy predictors return only probabilities.
PredictFn = Callable[[list[str]], list[float] | list[tuple[float, bool] | str | None]]


@dataclass
class LoadedModel:
    predict: PredictFn
    threshold: float
    calibrate: Callable[[list[float]], list[float]] | None
    info: dict[str, Any]


class ModelUnavailable(Exception):
    """The model cannot be used; the message is shown to the client."""


def _checkpoint_languages(payload: dict, digest: str) -> list[str]:
    """Require consistent declarations. The backbone and filename are shared across datasets."""
    declarations = []
    datasets = set()
    for section in (payload, payload.get("config", {}), payload.get("extra", {}), payload.get("metadata", {})):
        if not isinstance(section, dict):
            raise ModelUnavailable("invalid checkpoint metadata")
        for key in ("supported_languages", "training_languages", "languages", "language"):
            if key not in section:
                continue
            values = section[key]
            if isinstance(values, str):
                values = values.split(",")
            if not isinstance(values, (list, tuple, set)) or not values or not all(isinstance(v, str) for v in values):
                raise ModelUnavailable("invalid checkpoint language metadata")
            names = {normalize_language(v) for v in values}
            if not names.issubset(LANGUAGES):
                raise ModelUnavailable("unknown checkpoint language")
            declarations.append(names)
        for key in ("dataset", "dataset_name"):
            if key in section:
                datasets.add(str(section[key]).strip().lower())

    if datasets and datasets != {"primevul"}:
        raise ModelUnavailable("checkpoint dataset is not validated for C/C++ language scoring")
    if declarations:
        if not declarations[0].issubset(PRIMEVUL_LANGUAGES):
            raise ModelUnavailable("checkpoint languages are outside the validated C/C++ scope")
        if any(names != declarations[0] for names in declarations):
            raise ModelUnavailable("conflicting checkpoint language metadata")
        return sorted(declarations[0])
    if datasets == {"primevul"}:
        return list(PRIMEVUL_LANGUAGES)
    if not datasets and digest.startswith(_PRIMEVUL_SHA256_PREFIX):
        return list(PRIMEVUL_LANGUAGES)
    raise ModelUnavailable("checkpoint training languages are unknown")


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    return path


def checkpoint_path() -> Path:
    return _resolve(settings.ml_checkpoint_path)


def policy_path() -> Path:
    return _resolve(settings.ml_policy_path)


def _load_policy(path: Path) -> dict:
    if not path.exists():
        raise ModelUnavailable(
            f"decision policy not found ({path.name})"
        )

    policy = json.loads(path.read_text(encoding="utf-8"))

    # The same guard test_model.py applies: a policy fitted anywhere but the
    # validation split is not a policy this service will apply.
    if policy.get("selected_on") != "validation":
        raise ModelUnavailable("decision policy was not selected on validation")

    if "threshold" not in policy:
        raise ModelUnavailable("decision policy has no threshold")
    if type(policy["threshold"]) not in (int, float) or not 0 <= policy["threshold"] <= 1:
        raise ModelUnavailable("decision policy threshold must be a probability")

    return policy


def _build_torch_predictor(checkpoint: BinaryIO, device_name: str):
    """Load the checkpoint and return (predict_fn, payload)."""

    tokenizer_dir = _resolve(settings.ml_tokenizer_path) if settings.ml_tokenizer_path else None
    if tokenizer_dir is not None and not tokenizer_dir.is_dir():
        raise ModelUnavailable("local tokenizer directory not found; check ML_TOKENIZER_PATH")

    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ModelUnavailable(
            "torch/transformers are not installed (install requirements-ml.txt)"
        ) from error

    # backend.ml needs the repository root on sys.path. The API runs from
    # backend/, so add it here rather than requiring a particular cwd.
    import sys

    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.append(root)

    from backend.ml import config as ml_config
    from backend.ml.evaluation.evaluator import load_model_from_checkpoint
    from backend.ml.models.collate import make_collate_fn
    from backend.ml.preprocessing.chunk_dataset import chunk_function

    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    model, payload = load_model_from_checkpoint(checkpoint, device, local_files_only=settings.ml_offline)
    architecture = payload.get("config", {}).get("architecture")
    if architecture in {"HybridClassifier", "GATv2Classifier", "RGCNClassifier", "HierarchicalGraphCodeBERTClassifier"}:
        raise ModelUnavailable("This checkpoint requires graph inputs unavailable to the text scorer")
    model.eval()

    model_name = payload.get("config", {}).get("model_name", ml_config.MODEL_NAME)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir) if tokenizer_dir is not None else model_name,
            local_files_only=tokenizer_dir is not None or settings.ml_offline,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        raise ModelUnavailable(
            "tokenizer files unavailable or invalid; check ML_TOKENIZER_PATH or the Hugging Face cache"
        ) from error
    collate = make_collate_fn(tokenizer.pad_token_id)
    batch_size = max(1, settings.ml_batch_size)

    @torch.no_grad()
    def predict(sources: list[str]) -> list[tuple[float, bool]]:
        predictions: list[tuple[float, bool]] = []

        for start in range(0, len(sources), batch_size):
            items = []
            truncated = []
            for source in sources[start:start + batch_size]:
                chunks, was_truncated = chunk_function(source, tokenizer)
                items.append({"chunks": chunks, "target": 0})
                truncated.append(was_truncated)
            batch = collate(items)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                function_index=batch["function_index"].to(device),
                batch_size=len(items),
            )
            scores = torch.sigmoid(logits.float()).cpu().tolist()
            predictions.extend(zip(scores, truncated, strict=True))

        return predictions

    return predict, payload


_ROOT = Path(__file__).resolve().parents[3]
_PRODUCTION = _ROOT / "releases/v1.0/production.json"
_PRODUCTION_SHA = "191752ed331d1e8ba55f68ebf4e28ab63dc8d70e0b566a8ceec6a4c228d8b852"


def _load_hybrid(stream, policy, digest):
    import sys

    manifest_bytes = _PRODUCTION.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(manifest_bytes).hexdigest() != _PRODUCTION_SHA:
        raise ModelUnavailable("Hybrid production manifest mismatch")
    manifest = json.loads(manifest_bytes)
    if policy != manifest["policy"] or digest != manifest["checkpoint"]["sha256"]:
        raise ModelUnavailable("checkpoint or policy does not match the frozen Hybrid release")
    vocabulary = checkpoint_path().with_name("node_types.json").read_bytes()
    if hashlib.sha256(vocabulary).hexdigest() != manifest["vocabulary"]["sha256"]:
        raise ModelUnavailable("Hybrid vocabulary mismatch")
    if str(_ROOT) not in sys.path:
        sys.path.append(str(_ROOT))
    from backend.ml.hybrid_inference import HybridPredictor

    tokenizer = _resolve(settings.ml_tokenizer_path) if settings.ml_tokenizer_path else None
    predict = HybridPredictor(stream, vocabulary, manifest, settings.ml_device, tokenizer_path=tokenizer)
    return LoadedModel(predict, policy["threshold"], None, predict.info)


def _load() -> LoadedModel:
    checkpoint = checkpoint_path()

    if not checkpoint.exists():
        raise ModelUnavailable(
            f"model checkpoint not found ({checkpoint.name})"
        )

    policy = _load_policy(policy_path())

    expected = policy.get("checkpoint_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
        raise ModelUnavailable(
            "decision policy lacks a valid full checkpoint SHA-256. "
            "Restore the release policy or regenerate it from the matching validation evidence."
        )

    # Load from the verified handle even if the checkpoint path is replaced.
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected.lower():
            raise ModelUnavailable("decision policy checkpoint SHA-256 mismatch")
        stream.seek(0)
        if settings.ml_backend == "hybrid":
            return _load_hybrid(stream, policy, digest)
        device = "cpu" if settings.ml_device == "auto" else settings.ml_device
        predict, payload = _build_torch_predictor(stream, device)
    languages = _checkpoint_languages(payload, digest)

    calibrate = None
    calibration = policy.get("calibration") or {}

    if calibration.get("adopt") and calibration.get("parameters"):
        from backend.ml.evaluation.calibration import calibrator_from_dict

        calibrator = calibrator_from_dict(calibration["parameters"])

        def calibrate(values: list[float]) -> list[float]:
            import numpy as np

            return [float(v) for v in calibrator.predict(np.asarray(values))]

    info = {
        "supported_languages": languages,
        "model": payload.get("config", {}).get("model_name", "microsoft/codebert-base"),
        "trained_epochs": payload.get("epoch"),
        "calibrated": calibrate is not None,
        "policy_objective": policy.get("objective"),
    }

    return LoadedModel(
        predict=predict,
        threshold=float(policy["threshold"]),
        calibrate=calibrate,
        info=info,
    )


class MLScorer:
    """Lazily loaded, thread-safe holder for the classifier.

    A load failure is remembered, so a missing checkpoint costs one file
    check per process rather than one per request. `reset()` clears both
    (tests, or after a new checkpoint is dropped in).
    """

    def __init__(self, loader: Callable[[], LoadedModel] = _load):
        self._loader = loader
        self._lock = threading.Lock()
        self._model: LoadedModel | None = None
        self._error: str | None = None

    def reset(self) -> None:
        with self._lock:
            self._model = None
            self._error = None

    def get(self) -> LoadedModel:
        with self._lock:
            if self._model is not None:
                return self._model

            if self._error is not None:
                raise ModelUnavailable(self._error)

            try:
                self._model = self._loader()
            except ModelUnavailable as error:
                self._error = str(error)
                raise
            except Exception as error:  # noqa: BLE001
                logger.exception("failed to load the ML model")
                self._error = "model failed to load (see server log)"
                raise ModelUnavailable(self._error) from error

            logger.info("ML model loaded: %s", self._model.info)
            return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def status(self):
        # Health probes must not trigger inference or wait on a cold start.
        model = self._model
        if model is not None:
            return {"status": "loaded", "model": dict(model.info), "threshold": model.threshold}
        if self._error:
            return {"status": "unavailable", "reason": "model loading failed"}
        return None


_scorer = MLScorer()


def get_scorer() -> MLScorer:
    return _scorer


def set_scorer(scorer: MLScorer) -> MLScorer:
    """Replace the process-wide scorer; returns the previous one."""

    global _scorer
    previous, _scorer = _scorer, scorer
    return previous


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------


def _unavailable(reason: str, language: str) -> dict[str, Any]:
    return {
        "available": False,
        "scope": "function",
        "reason": reason,
        "language": language,
        "functions": [],
        "model": {"name": "Hybrid R-GCN V2" if settings.ml_backend == "hybrid" else "CodeBERT"},
    }


def score_code(code: str, language: str) -> dict[str, Any]:
    """Score every function in `code`. Never raises.

    Returns the `ml_prediction` section of the analysis response.
    """

    language = normalize_language(language) or language
    if not ml_eligible(language):
        return {
            **_unavailable("Static analysis only. ML scoring is validated for C/C++ only", language),
            "unsupported_language": True,
        }
    if not settings.ml_enabled:
        return _unavailable("ML scoring is disabled (ML_ENABLED=false)", language)

    try:
        model = get_scorer().get()
    except ModelUnavailable as error:
        return _unavailable(str(error), language)

    supported = model.info.get("supported_languages", [])
    if not supported:
        return _unavailable("checkpoint training languages are unknown", language)
    if not ml_supported(language, supported):
        return {
            **_unavailable(f"{language} is unsupported by this checkpoint", language),
            "unsupported_language": True,
        }

    try:
        units = extract_functions(code, language)
        limit = max(1, settings.ml_max_functions)
        limited = max(0, len(units) - limit)
        unscored = []
        units = units[:limit]

        raw = []
        truncated = []
        scored = []
        sources = [unit.code for unit in units]
        if model.info.get("name") == "Hybrid R-GCN V2" and len(sources) == 1 and sources[0].strip() == code.strip():
            # Preserve leading and trailing whitespace on standalone functions.
            # The trained tokenizer uses offsets in the unmodified input.
            sources[0] = code
        predictions = model.predict(sources)
        if len(predictions) != len(units):
            return _unavailable(f"model returned {len(predictions)} scores for {len(units)} functions", language)
        for unit, prediction in zip(units, predictions, strict=True):
            if prediction is None or isinstance(prediction, str):
                unscored.append({"name": unit.name, "start_line": unit.start_line, "end_line": unit.end_line,
                                 "reason": prediction or "extraction_failure"})
                continue
            scored.append(unit)
            probability, was_truncated = prediction if isinstance(prediction, tuple) else (prediction, False)
            raw.append(float(probability))
            truncated.append(was_truncated)
        skipped = limited + len(unscored)
        if not scored:
            return {**_unavailable("No usable function graph", language),
                    "functions_skipped": skipped, "model": dict(model.info),
                    "unscored": unscored, "functions_limited": limited}
        units = scored
        scores = model.calibrate(raw) if model.calibrate else raw
        if len(raw) != len(units) or len(scores) != len(units):
            raise ValueError(f"model returned {len(scores)} scores for {len(units)} functions")
        if any(not 0 <= score <= 1 for score in scores):
            raise ValueError("invalid model probability")
    except Exception:  # noqa: BLE001
        logger.exception("ML scoring failed")
        return _unavailable("ML scoring failed (see server log)", language)

    functions = [
        {
            "name": unit.name,
            "start_line": unit.start_line,
            "end_line": unit.end_line,
            "score": score if model.info.get("name") == "Hybrid R-GCN V2" else round(score, 6),
            "threshold_margin": score - model.threshold,
            "flagged": score >= model.threshold,
            "truncated": was_truncated,
        }
        for unit, score, was_truncated in zip(units, scores, truncated, strict=True)
    ]

    top = max(functions, key=lambda item: item["score"])

    return {
        "available": True,
        "scope": "function",
        "unscored": unscored,
        "functions_limited": limited,
        "reason": None,
        "language": language,
        "threshold": model.threshold,
        "max_score": top["score"],
        "flagged": any(item["flagged"] for item in functions),
        "flagged_count": sum(item["flagged"] for item in functions),
        "functions": functions,
        "functions_skipped": skipped,
        "functions_truncated": sum(truncated),
        "model": dict(model.info),
        "note": (
            "Scores rank whole functions for review. Line ranges identify functions, not vulnerable lines. "
            "The signed margin is score minus threshold, not statistical confidence. "
            "Near-threshold decisions can change with precision. Truncation can omit relevant code. "
            "Project and function size can affect accuracy. Static risk is unchanged."
        ),
    }


def ml_status() -> dict[str, Any]:
    """Cheap status for /health. Never loads the model."""

    if not settings.ml_enabled:
        return {"status": "disabled"}

    scorer = get_scorer()
    if state := scorer.status():
        return state

    paths = [checkpoint_path(), policy_path()]
    if settings.ml_backend == "hybrid":
        paths.extend([_PRODUCTION, checkpoint_path().with_name("node_types.json")])
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return {"status": "unavailable", "missing": missing}

    return {"status": "not_loaded", "backend": settings.ml_backend}
