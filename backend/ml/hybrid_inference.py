"""Frozen v2 online inference. No dataset, optimizer or writable feature cache."""
import logging
import threading
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import torch
from torch_geometric.data import Batch

from backend.ml.embeddings.cpg_alignment import align_cpg_to_bpe
from backend.ml.embeddings.embedding_cache import EncoderFingerprint, _tokenizer_hash
from backend.ml.embeddings.node_embeddings import FrozenGraphCodeBERT
from backend.ml.evaluation.evaluator import load_model_from_checkpoint
from backend.ml.graphs.extraction import ExtractionFailure, GraphLimits, extract_function
from backend.ml.graphs.pyg import graph_features
from backend.ml.graphs.relations import RELATION_IDS, REVERSE_RELATION_IDS
from backend.ml.graphs.vocabulary import NodeTypeVocabulary
from backend.ml.models.graphcodebert_dataset import collate_graphcodebert

log = logging.getLogger("codesentinel.hybrid")


def check_schema(manifest):
    relations = {"forward": dict(RELATION_IDS), "reverse": dict(REVERSE_RELATION_IDS)}
    if relations != manifest["relations"]:
        raise ValueError("Hybrid relation schema mismatch")
    settings = manifest["preprocessing"]
    architecture = manifest["architecture"]
    options = settings["options"]
    if (settings["migration"] != "v2" or settings["grammar"] != "auto" or not settings["coarsen"]
            or settings["dfg"] != "retained" or settings["storage"] != "float16"
            or settings["pooling"] != "mean-visible" or not settings["add_reverse"]
            or architecture["graph"]["num_relations"] != len(RELATION_IDS) * 2
            or architecture["graph"]["input_dim"] != settings["input_dim"]
            or options != dict(max_length=architecture["max_length"], max_chunks=architecture["max_chunks"],
                               overlap=architecture["chunk_overlap"])):
        raise ValueError("Hybrid preprocessing mismatch")


class HybridPredictor:
    """Process one function at a time, with a bounded number of chunks in flight."""

    def __init__(self, stream, vocabulary, manifest, device, *, tokenizer_path=None):
        if not hasattr(stream, "read"):
            raise ValueError("Inference requires a verified checkpoint stream")
        check_schema(manifest)
        self.lock = threading.Lock()
        self.options = manifest["preprocessing"]["options"]
        self.limits = GraphLimits(**{key: manifest["preprocessing"][key] for key in ("max_nodes", "max_edges")})
        self.vocabulary = NodeTypeVocabulary.model_validate_json(vocabulary)
        # The pinned epoch-2 file contains a NumPy RNG array. Keep the stream
        # loader in weights-only mode and scope the extra types to this load.
        rng_types = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
        with torch.serialization.safe_globals(rng_types):
            self.model, payload = load_model_from_checkpoint(
                stream, torch.device("cpu"), chunk_micro_batch=4, local_files_only=True,
            )
        if (payload["config"] != manifest["architecture"] or payload["epoch"] + 1 != manifest["epoch"]
                or payload["extra"]["best_epoch"] != manifest["epoch"]):
            raise ValueError("Hybrid checkpoint architecture or epoch mismatch")
        del payload
        self.model.requires_grad_(False).eval()
        name = manifest["architecture"]["transformer"]["model_name"]
        self.encoder = FrozenGraphCodeBERT.from_pretrained(name, device="cpu", chunk_batch_size=16)
        if tokenizer_path:
            from transformers import AutoTokenizer

            self.encoder.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, use_fast=True)
        self.encoder.encoder.half()
        fingerprints = manifest["fingerprints"]
        if _tokenizer_hash(self.encoder.tokenizer) != fingerprints["tokenizer"]:
            raise ValueError("GraphCodeBERT tokenizer mismatch")
        if EncoderFingerprint(self.encoder)._model_hash() != fingerprints["model"]:
            raise ValueError("GraphCodeBERT encoder mismatch")
        self.info = dict(name=manifest["name"], model=name, epoch=manifest["epoch"],
                         supported_languages=manifest["languages"], checkpoint_sha256=manifest["checkpoint"]["sha256"],
                         policy_objective=manifest["policy"]["objective"], calibrated=False)
        if device != "cpu" and torch.cuda.is_available():
            try:
                self._move("cuda")
                return
            except RuntimeError:
                log.warning("CUDA initialization failed, using CPU", exc_info=True)
        self._move("cpu")

    def _move(self, device):
        self.model.to(device)
        # CPU half-precision kernels can be unavailable or extremely slow.
        # Promote the verified FP16 weights and retain the FP16 cache boundary.
        self.encoder.encoder.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
        self.encoder.chunk_batch_size = 16 if device == "cuda" else 1
        self.model.chunk_micro_batch = 4 if device == "cuda" else 1
        self.encoder.device = torch.device(device)
        self.info["device"] = device

    def prepare(self, source):
        # The schema requires a binary label. It is discarded before model input.
        result = extract_function(source, "auto", 0, coarsen=True, limits=self.limits)
        if isinstance(result, ExtractionFailure):
            return result.reason
        alignment = align_cpg_to_bpe(source, result.graph, self.encoder.tokenizer, **self.options)
        if not alignment.chunks or not any(n.tokens for n in alignment.nodes):
            return "alignment_failure"
        return result, alignment

    def _forward(self, result, alignment):
        device = self.encoder.device
        embeddings = self.encoder.encode_aligned(alignment)
        if not embeddings.matched.any():
            return "alignment_failure"
        # Training caches quantize FP32 pooled values to FP16 before PyG conversion.
        embeddings = replace(embeddings, embeddings=embeddings.embeddings.half())
        graph = graph_features(result.graph, embeddings, self.vocabulary, add_reverse=True, semantic_dim=768)
        del graph.y
        batch = Batch.from_data_list([graph]).to(device)
        text = collate_graphcodebert([{"chunks": alignment.chunks, "target": 0}],
                                    tokenizer=self.encoder.tokenizer, max_length=self.options["max_length"])
        inputs = {k: text[k].to(device) for k in ("input_ids", "position_idx", "attention_mask", "function_index")}
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext():
            logits = self.model(batch, batch_size=1, **inputs)
        if logits.shape != (1,) or not torch.isfinite(logits).all():
            raise ValueError("invalid Hybrid logit")
        return torch.sigmoid(logits.float()).item(), alignment.truncated or result.pruning.truncated

    @torch.inference_mode()
    def __call__(self, sources):
        scores = []
        with self.lock:
            for source in sources:
                prepared = self.prepare(source)
                if isinstance(prepared, str):
                    # Return a stable failure code, never parser output or source.
                    scores.append(prepared)
                    continue
                try:
                    score = self._forward(*prepared)
                except RuntimeError:
                    if self.encoder.device.type != "cuda":
                        raise
                    log.warning("CUDA inference failed, retrying on CPU", exc_info=True)
                else:
                    scores.append(score)
                    continue
                # Leave the exception scope before retrying so the failed
                # forward's traceback no longer holds GPU tensors.
                self._move("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                score = self._forward(*prepared)
                scores.append(score)
        return scores
