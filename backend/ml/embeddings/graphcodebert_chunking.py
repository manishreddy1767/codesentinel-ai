"""Sliding windows over a single full-function GraphCodeBERT alignment."""

from bisect import bisect_left

from backend.ml import config
from backend.ml.embeddings.graphcodebert import DFGAlignment, align_dfg_to_bpe


def build_graph_chunks(
    alignment: DFGAlignment,
    *,
    max_length: int = config.MAX_LENGTH,
    overlap: int = config.CHUNK_OVERLAP,
    max_chunks: int = config.MAX_CHUNKS_PER_FUNCTION,
) -> tuple[list[DFGAlignment], bool]:
    """Return window-local alignments for build_graph_inputs and a truncation flag.

    Window bounds are positions in the original BOS-prefixed sequence. Each
    complete node costs one additional position. Overlap counts BPE tokens
    only and is capped to guarantee progress. Dependencies never cross windows.
    Truncation means the chunk cap omitted code or a node could not be retained
    in any window (for example, an identifier longer than the context).
    """
    chunks, truncated, _ = _chunks_with_starts(alignment, max_length, overlap, max_chunks)
    return chunks, truncated


def _chunks_with_starts(alignment, max_length, overlap, max_chunks):
    """Also retain each window's first full-sequence BPE position."""
    if not 3 <= max_length <= 512:
        raise ValueError("max_length must be between 3 and 512")
    if overlap < 0 or max_chunks < 1:
        raise ValueError("overlap must be nonnegative and max_chunks must be positive")
    ids, spans = alignment.input_ids, alignment.dfg_to_code
    if len(ids) < 2 or not len(spans) == len(alignment.node_ids) == len(alignment.dfg_to_dfg):
        raise ValueError("invalid DFG alignment lengths")
    starts = [left for left, _ in spans]
    if any(not 1 <= left < right < len(ids) for left, right in spans) or starts != sorted(starts):
        raise ValueError("expected source-ordered DFG spans within the code body")
    if any(not 0 <= j < len(spans) for links in alignment.dfg_to_dfg for j in links):
        raise ValueError("invalid DFG dependency index")

    chunks = []
    window_starts = []
    retained = set()
    start, tail = 1, len(ids) - 1
    budget = max_length - 2
    while True:
        # Find the largest prefix that fits. Completing an identifier adds
        # all its nodes at once (e.g. the USE and DEF of an increment).
        first = bisect_left(starts, start)
        stop = start + budget
        candidates = range(first, bisect_left(starts, stop, lo=first))
        ends = sorted(spans[i][1] for i in candidates)
        for end in ends:
            if end > stop:
                break
            # Reserve one position per node until its own last token is
            # displaced. Keep at least one code token even at minimum capacity.
            stop = max(start + 1, stop - 1)
        # Spare positions after the last code token can accommodate nodes.
        stop = min(stop, tail)

        rows = [i for i in candidates if spans[i][1] <= stop][:budget - (stop - start)]
        local = {old: new for new, old in enumerate(rows)}
        retained.update(rows)
        window_starts.append(start)
        chunks.append(DFGAlignment(
            input_ids=[ids[0], *ids[start:stop], ids[-1]],
            node_ids=[alignment.node_ids[i] for i in rows],
            dfg_to_code=[(spans[i][0] - start + 1, spans[i][1] - start + 1) for i in rows],
            dfg_to_dfg=[[local[j] for j in alignment.dfg_to_dfg[i] if j in local] for i in rows],
        ))
        if stop == tail or len(chunks) == max_chunks:
            return chunks, stop < tail or len(retained) < len(spans), window_starts

        # Back up to include an identifier cut at the right boundary, even
        # with zero requested overlap. Never repeat the same starting position.
        next_start = max(start + 1, stop - overlap)
        for i in candidates:
            left, right = spans[i]
            if start < left < next_start and left < stop < right:
                next_start = left
                break
        start = next_start


def chunk_graph_function(code: str, dfg: dict, tokenizer, **kwargs) -> tuple[list[DFGAlignment], bool]:
    """Tokenize once so window boundaries never change BPE segmentation."""
    return build_graph_chunks(align_dfg_to_bpe(code, dfg, tokenizer), **kwargs)
