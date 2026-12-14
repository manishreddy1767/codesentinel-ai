"""Graph-guided encoding of chunks with one raw logit per source function."""

import torch

from backend.ml.embeddings.graphcodebert import graph_encoder_inputs
from backend.ml.models.codebert_classifier import HierarchicalCodeBERTClassifier


class HierarchicalGraphCodeBERTClassifier(HierarchicalCodeBERTClassifier):
    """Reuse the baseline's pooling, classification head and memory controls."""

    def __init__(
        self,
        model_name: str = "microsoft/graphcodebert-base",
        *,
        encoder=None,
        local_files_only: bool = True,
        **kwargs,
    ):
        if encoder is None:
            from transformers import AutoModel

            encoder = AutoModel.from_pretrained(
                model_name, add_pooling_layer=False, local_files_only=local_files_only
            )
        super().__init__(model_name=model_name, encoder=encoder, **kwargs)

    def arch_config(self) -> dict:
        return {**super().arch_config(), "architecture": type(self).__name__}

    def _encode_graph_chunks(self, input_ids, position_idx, attention_mask):
        pooled = []
        table = self.encoder.get_input_embeddings()
        for start in range(0, len(input_ids), self.chunk_micro_batch):
            window = slice(start, start + self.chunk_micro_batch)
            positions = position_idx[window]
            inputs = graph_encoder_inputs(input_ids[window], positions, attention_mask[window], table)
            hidden = self.encoder(**inputs).last_hidden_state
            if self.chunk_pooling == "cls":
                pooled.append(hidden[:, 0])
            else:
                # Include DFG nodes and code, excluding only padding.
                active = positions.ne(1).unsqueeze(-1)
                pooled.append((hidden * active).sum(1) / active.sum(1).clamp_min(1))
        return torch.cat(pooled)

    def encode_functions(
        self,
        input_ids: torch.Tensor,
        position_idx: torch.Tensor,
        attention_mask: torch.Tensor,
        function_index: torch.Tensor,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Return [batch_size, hidden_size] embeddings before classifier dropout.

        Row i pools chunks with function_index == i. Gradients flow through
        pooling and the encoder so fusion heads can fine-tune both.
        """
        if input_ids.ndim != 2 or not len(input_ids) or function_index.shape != (len(input_ids),):
            raise ValueError("expected a nonempty chunk batch with one function index per chunk")
        if batch_size is None:
            batch_size = int(function_index.max().item()) + 1
        chunks = self._encode_graph_chunks(input_ids, position_idx, attention_mask)
        return self._aggregate(chunks, function_index, batch_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_idx: torch.Tensor,
        attention_mask: torch.Tensor,
        function_index: torch.Tensor,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Return one standalone classification logit per function."""
        functions = self.encode_functions(input_ids, position_idx, attention_mask, function_index, batch_size)
        return self.classifier(self.dropout(functions)).squeeze(-1)
