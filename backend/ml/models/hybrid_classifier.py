"""Late fusion of aligned GraphCodeBERT and graph representations."""

import torch
from torch import nn


class HybridClassifier(nn.Module):
    """Own both branches and replace their standalone heads with a shared head."""

    def __init__(self, transformer, gnn, dropout=0.2):
        super().__init__()
        self.transformer = transformer
        self.gnn = gnn
        transformer.classifier = nn.Identity()
        gnn.classifier = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(transformer.hidden_size + gnn.config.hidden_dim, 1)

    @property
    def chunk_micro_batch(self):
        return self.transformer.chunk_micro_batch

    @chunk_micro_batch.setter
    def chunk_micro_batch(self, value):
        self.transformer.chunk_micro_batch = value

    def arch_config(self):
        return dict(architecture=type(self).__name__, transformer=self.transformer.arch_config(),
                    graph=self.gnn.arch_config(), dropout=self.dropout.p)

    def forward(self, graphs, **inputs):
        text = self.transformer.encode_functions(**inputs)
        graph = self.gnn.encode_graphs(graphs)
        if len(text) != len(graph):
            raise ValueError("expected one graph per function")
        fused = torch.cat((text, graph), dim=-1)
        return self.classifier(self.dropout(fused)).squeeze(-1)
