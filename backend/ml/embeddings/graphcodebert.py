"""Align a single function's Tree-sitter DFG with GraphCodeBERT code tokens."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import torch


@dataclass
class DFGAlignment:
    """Rows follow source order, with original DFG IDs retained for lookup.

    dfg_to_code[i] is a half-open span in input_ids, including the BOS offset.
    dfg_to_dfg[i] lists zero-based dependency rows (USE attends to DEF).
    input_ids contains only code and special tokens, before graph nodes are appended.
    """

    input_ids: list[int]
    node_ids: list[int]
    dfg_to_code: list[tuple[int, int]]
    dfg_to_dfg: list[list[int]]


@dataclass
class _CodeTokens:
    source: bytes
    ids: list[int]
    starts: list[int]
    ends: list[int]
    positions: list[int]

    def overlap(self, start, end):
        return bisect_right(self.ends, start), bisect_left(self.starts, end)


def _tokenize_source(code, tokenizer):
    if not tokenizer.is_fast:
        raise ValueError("DFG alignment requires a fast tokenizer with offset mappings")

    encoded = tokenizer(code, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = encoded["input_ids"]
    if ids[0] != tokenizer.bos_token_id or ids[-1] != tokenizer.eos_token_id:
        raise ValueError("expected GraphCodeBERT BOS and EOS tokens")

    # Tree-sitter measures bytes. Multiple byte-level pieces can cover the
    # same Unicode character, so keep both the first and last overlapping token.
    byte_at = [0]
    for char in code:
        byte_at.append(byte_at[-1] + len(char.encode("utf-8")))
    starts, ends, positions = [], [], []
    for i, (left, right) in enumerate(encoded["offset_mapping"]):
        if 0 < i < len(ids) - 1 and left < right:
            starts.append(byte_at[left])
            ends.append(byte_at[right])
            positions.append(i)

    return _CodeTokens(code.encode("utf-8"), ids, starts, ends, positions)


def align_dfg_to_bpe(code: str, dfg: dict, tokenizer, *, max_length: int | None = None) -> DFGAlignment:
    """Tokenize the exact source parsed by build_dfg, using a fast RoBERTa tokenizer.

    max_length caps the code sequence including BOS/EOS. Drop partially or
    fully truncated identifiers and reindex all remaining dependencies.
    """
    if max_length is not None and max_length < 2:
        raise ValueError("max_length must leave room for BOS and EOS")
    return _align_dfg(_tokenize_source(code, tokenizer), dfg, max_length)


def _align_dfg(tokens: _CodeTokens, dfg: dict, max_length: int | None = None) -> DFGAlignment:
    source, ids = tokens.source, tokens.ids
    starts, ends, positions = tokens.starts, tokens.ends, tokens.positions
    if max_length is not None and len(ids) > max_length:
        ids = ids[:max_length - 1] + [ids[-1]]

    rows = {}
    spans = []
    for node in sorted(dfg["nodes"], key=lambda n: (n["start_byte"], n["id"])):
        start, end = node["start_byte"], node["end_byte"]
        if not 0 <= start < end <= len(source) or source[start:end] != node["variable"].encode("utf-8"):
            raise ValueError(f"DFG node {node['id']} does not match source bytes")
        first, stop = tokens.overlap(start, end)
        if first >= stop or starts[first] > start or ends[stop - 1] < end:
            raise ValueError(f"incomplete tokenizer offsets for DFG node {node['id']}")
        span = (positions[first], positions[stop - 1] + 1)
        if span[1] <= len(ids) - 1:
            rows[node["id"]] = len(spans)
            spans.append(span)

    dependencies = [set() for _ in spans]
    for edge in dfg["edges"]:
        definition, use = edge["source"], edge["target"]
        if definition in rows and use in rows:
            dependencies[rows[use]].add(rows[definition])

    return DFGAlignment(ids, list(rows), spans, [sorted(indices) for indices in dependencies])


def graph_encoder_inputs(input_ids, position_idx, attention_mask, word_embeddings):
    """Convert collated GraphCodeBERT tensors to RoBERTa encoder arguments."""
    if input_ids.ndim != 2 or position_idx.shape != input_ids.shape:
        raise ValueError("expected input_ids and position_idx shaped [N, L]")
    n, length = input_ids.shape
    if attention_mask.shape != (n, length, length) or attention_mask.dtype != torch.bool:
        raise ValueError("expected boolean graph attention_mask shaped [N, L, L]")

    words = word_embeddings(input_ids)
    # Only node-to-token edges contribute to initialization. Avoid expanding
    # the hidden dimension over the full [N, L, L] visibility matrix.
    nodes = position_idx == 0
    links = nodes.unsqueeze(2) & (position_idx > 1).unsqueeze(1) & attention_mask
    weights = links.to(words.dtype)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    averages = torch.bmm(weights, words)
    embeddings = torch.where(nodes.unsqueeze(-1), averages, words)
    bias = words.new_zeros(attention_mask.shape).masked_fill_(~attention_mask, torch.finfo(words.dtype).min)
    return {
        "inputs_embeds": embeddings,
        "position_ids": position_idx,
        "attention_mask": bias.unsqueeze(1),
    }


@dataclass
class GraphCodeBERTInput:
    """One sequence of code, DFG nodes, then padding. True means attention is allowed."""

    input_ids: torch.Tensor
    position_idx: torch.Tensor
    attention_mask: torch.Tensor
    node_ids: list[int]

    def encoder_inputs(self, word_embeddings: torch.nn.Embedding) -> dict[str, torch.Tensor]:
        """Prepare a single-example batch for model(**inputs) using model.get_input_embeddings()."""
        device = word_embeddings.weight.device
        return graph_encoder_inputs(
            self.input_ids[None].to(device),
            self.position_idx[None].to(device),
            self.attention_mask[None].to(device),
            word_embeddings,
        )


def build_graph_inputs(
    alignment: DFGAlignment, tokenizer, *, max_length: int = 512, pad_to_max_length: bool = False
) -> GraphCodeBERTInput:
    """Reserve code positions 2 onward, node position 0 and padding position 1.

    Code takes priority. Keep the first nodes that fit and omit links to
    discarded nodes. Limit code separately in align_dfg_to_bpe to reserve space.
    """
    code_len = len(alignment.input_ids)
    if tokenizer.pad_token_id != 1 or tokenizer.unk_token_id is None:
        raise ValueError("expected GraphCodeBERT padding and unknown tokens")
    if not 2 <= code_len <= max_length <= 512:
        raise ValueError("code and special tokens must fit within max_length (at most 512)")
    if not len(alignment.node_ids) == len(alignment.dfg_to_code) == len(alignment.dfg_to_dfg):
        raise ValueError("inconsistent DFG alignment lengths")

    node_ids = alignment.node_ids[:max_length - code_len]
    active = code_len + len(node_ids)
    length = max_length if pad_to_max_length else active
    ids = torch.full((length,), tokenizer.pad_token_id, dtype=torch.long)
    ids[:code_len] = torch.tensor(alignment.input_ids)
    ids[code_len:active] = tokenizer.unk_token_id
    positions = torch.ones_like(ids)
    positions[:code_len] = torch.arange(2, code_len + 2)
    positions[code_len:active] = 0

    mask = torch.zeros((length, length), dtype=torch.bool)
    mask[:code_len, :code_len] = True
    mask[[0, code_len - 1], :active] = True
    for i in range(len(node_ids)):
        row = code_len + i
        start, end = alignment.dfg_to_code[i]
        if not 1 <= start < end <= code_len - 1:
            raise ValueError(f"invalid code span for DFG row {i}")
        mask[row, start:end] = True
        mask[start:end, row] = True
        for dependency in alignment.dfg_to_dfg[i]:
            if not 0 <= dependency < len(alignment.node_ids):
                raise ValueError(f"invalid dependency for DFG row {i}")
            if dependency < len(node_ids):
                mask[row, code_len + dependency] = True

    return GraphCodeBERTInput(ids, positions, mask, node_ids)
