"""Frozen GraphCodeBERT features for one source function at a time.

    encoder = FrozenGraphCodeBERT.from_pretrained(chunk_batch_size=2)
    result = encoder.encode(code, graph)
    matched_vectors = result.embeddings[result.matched]
"""

from dataclasses import dataclass

import torch

from backend.ml import config
from backend.ml.graphs import FunctionGraph

from .cpg_alignment import CPGAlignment, align_cpg_to_bpe
from .graphcodebert import build_graph_inputs, graph_encoder_inputs


@dataclass(frozen=True)
class NodeEmbeddings:
    """CPU tensors in graph.nodes order. Unmatched rows are exactly zero.

    Partial spans average only visible tokens. The node mask reports lost
    code tokens, while the function flag includes omitted DFG events.
    """

    node_ids: tuple[int, ...]
    embeddings: torch.Tensor
    token_counts: torch.Tensor
    truncated_mask: torch.Tensor
    truncated: bool

    @property
    def matched(self) -> torch.Tensor:
        return self.token_counts > 0


class FrozenGraphCodeBERT:
    """Own and freeze the supplied encoder. Batch size is measured in chunks."""

    def __init__(self, encoder, tokenizer, *, device=None, chunk_batch_size: int = 2):
        if type(chunk_batch_size) is not int or chunk_batch_size < 1:
            raise ValueError("chunk_batch_size must be a positive integer")
        self.device = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder.requires_grad_(False).eval().to(self.device)
        self.tokenizer = tokenizer
        self.chunk_batch_size = chunk_batch_size

    @classmethod
    def from_pretrained(
        cls, model_name="microsoft/graphcodebert-base", *, local_files_only=True,
        device=None, chunk_batch_size: int = 2,
    ):
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=local_files_only)
        encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False, local_files_only=local_files_only)
        return cls(encoder, tokenizer, device=device, chunk_batch_size=chunk_batch_size)

    @torch.inference_mode()
    def _encode_batch(self, chunks):
        # Construct dense attention masks only for this batch. Return code
        # states to CPU before constructing the next batch's GPU tensors.
        width = max(len(c.input_ids) + len(c.node_ids) for c in chunks)
        inputs = [
            build_graph_inputs(c, self.tokenizer, max_length=width, pad_to_max_length=True)
            for c in chunks
        ]
        args = graph_encoder_inputs(
            torch.stack([x.input_ids for x in inputs]).to(self.device),
            torch.stack([x.position_idx for x in inputs]).to(self.device),
            torch.stack([x.attention_mask for x in inputs]).to(self.device),
            self.encoder.get_input_embeddings(),
        )
        hidden = self.encoder(**args).last_hidden_state
        code_width = max(len(c.input_ids) for c in chunks)
        return hidden[:, :code_width].to(device="cpu", dtype=torch.float32)

    def encode_aligned(self, alignment: CPGAlignment) -> NodeEmbeddings:
        """Pool once across all visible tokens, without averaging chunk means."""
        self.encoder.eval()
        chunks = alignment.chunks
        counts = torch.tensor([len(n.tokens) for n in alignment.nodes], dtype=torch.long)
        size = self.encoder.config.hidden_size
        if counts.any():
            width = max(len(c.input_ids) for c in chunks)
            states = torch.zeros((len(chunks), width, size), dtype=torch.float32)
            for start in range(0, len(chunks), self.chunk_batch_size):
                batch = chunks[start:start + self.chunk_batch_size]
                hidden = self._encode_batch(batch)
                states[start:start + len(batch), :hidden.size(1)] = hidden
            embeddings = alignment.pool(states)
        else:
            embeddings = torch.zeros((len(alignment.nodes), size), dtype=torch.float32)
        return NodeEmbeddings(
            node_ids=tuple(n.node_id for n in alignment.nodes),
            embeddings=embeddings,
            token_counts=counts,
            truncated_mask=torch.tensor([n.truncated for n in alignment.nodes], dtype=torch.bool),
            truncated=alignment.truncated,
        )

    def encode(
        self, code: str, graph: FunctionGraph, *, dfg: dict | None = None,
        max_length: int = config.MAX_LENGTH, overlap: int = config.CHUNK_OVERLAP,
        max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
    ) -> NodeEmbeddings:
        """Encode the exact source used to extract the graph."""
        alignment = align_cpg_to_bpe(
            code, graph, self.tokenizer, dfg=dfg, max_length=max_length,
            overlap=overlap, max_chunks=max_chunks,
        )
        return self.encode_aligned(alignment)
