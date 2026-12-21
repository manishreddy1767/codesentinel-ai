"""Align typed CPG nodes to code positions in GraphCodeBERT hidden states."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import NamedTuple

import torch

from backend.ml import config
from backend.ml.graphs import EdgeType, FunctionGraph, NodeType

from .graphcodebert import DFGAlignment, _align_dfg, _tokenize_source
from .graphcodebert_chunking import _chunks_with_starts


class TokenPosition(NamedTuple):
    chunk: int
    position: int


@dataclass(frozen=True)
class NodeAlignment:
    node_id: int
    tokens: tuple[TokenPosition, ...]
    truncated: bool


@dataclass
class CPGAlignment:
    chunks: list[DFGAlignment]
    nodes: tuple[NodeAlignment, ...]
    truncated: bool

    def pool(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Mean visible contextual tokens per node, or zero for an empty row.

        Input is [chunks, padded sequence length, hidden size] for this
        function. Output rows follow graph.nodes, even for sparse node IDs.
        """
        if (hidden_states.ndim != 3 or hidden_states.size(0) != len(self.chunks)
                or hidden_states.size(1) < max(len(c.input_ids) for c in self.chunks)):
            raise ValueError("expected contextual states matching the aligned chunks")
        # Use the v2 feature builder's FP32 segmented mean. Empty bags yield zeros.
        width = hidden_states.size(1)
        counts = torch.tensor([len(n.tokens) for n in self.nodes], device=hidden_states.device, dtype=torch.long)
        ids = torch.tensor([j * width + p for n in self.nodes for j, p in n.tokens],
                           device=hidden_states.device, dtype=torch.long)
        return torch.nn.functional.embedding_bag(
            ids, hidden_states.flatten(0, 1), counts.cumsum(0) - counts, mode="mean",
        )


def _graph_dfg(graph, source):
    """Use retained DFG events and IDs when no separate encoder DFG is supplied."""
    nodes = []
    for node in graph.nodes:
        if node.graph_type != NodeType.DFG:
            continue
        start, end = node.span.start_byte, node.span.end_byte
        if start < end:
            nodes.append(dict(id=node.id, start_byte=start, end_byte=end,
                              variable=source[start:end].decode("utf-8")))
    edges = [dict(source=e.source, target=e.target) for e in graph.edges if e.type == EdgeType.DEF_USE]
    return {"nodes": nodes, "edges": edges}


def align_cpg_to_bpe(
    code: str, graph: FunctionGraph, tokenizer, *, dfg: dict | None = None,
    max_length: int = config.MAX_LENGTH, overlap: int = config.CHUNK_OVERLAP,
    max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
) -> CPGAlignment:
    """Tokenize the original source once and return encoder chunks and node links.

    Pass the original DFG when matching windows built before CPG pruning.
    Missing and zero-width spans have no links. A partially truncated node
    keeps its visible BPE pieces. The overall flag also covers omitted DFG
    events, while node flags only report omitted contextual code tokens.
    """
    tokens = _tokenize_source(code, tokenizer)
    for node in graph.nodes:
        if node.span and node.span.end_byte > len(tokens.source):
            raise ValueError(f"CPG node {node.id} extends beyond source bytes")
    if dfg is None:
        dfg = _graph_dfg(graph, tokens.source)
    full = _align_dfg(tokens, dfg)
    chunks, truncated, starts = _chunks_with_starts(full, max_length, overlap, max_chunks)

    # Key by absolute BPE position, not token ID or character offset. Even
    # several pieces of a single Unicode character must remain distinct.
    best = {}
    for i, (chunk, start) in enumerate(zip(chunks, starts, strict=True)):
        last = len(chunk.input_ids) - 2
        for pos in range(1, last + 1):
            absolute = start + pos - 1
            context = min(pos - 1, last - pos)
            if absolute not in best or context > best[absolute][0]:
                best[absolute] = (context, TokenPosition(i, pos))

    # The chunker covers a contiguous prefix. Binary search avoids scanning
    # the entire omitted tail for every enclosing statement.
    visible = bisect_right(tokens.positions, max(best, default=0))
    rows = []
    for node in graph.nodes:
        span = node.span
        if span is None or span.start_byte == span.end_byte:
            rows.append(NodeAlignment(node.id, (), False))
            continue
        first, stop = tokens.overlap(span.start_byte, span.end_byte)
        links = tuple(best[p][1] for p in tokens.positions[first:min(stop, visible)])
        rows.append(NodeAlignment(node.id, links, len(links) < stop - first))
    return CPGAlignment(chunks, tuple(rows), truncated)
