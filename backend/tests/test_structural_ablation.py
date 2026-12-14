"""Synthetic checks for GNN comparisons without semantic inputs."""

import pytest
import torch
from torch_geometric.loader import DataLoader

from backend.ml.graphs import GraphRecord, NodeTypeVocabulary, write_graph_shards
from backend.ml.graphs.extraction import extract_function
from backend.ml.graphs.pyg import to_pyg_data
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.models.gatv2_classifier import GATv2Classifier
from backend.ml.models.gnn_config import GNNConfig
from backend.ml.models.rgcn_classifier import RGCNClassifier


def test_paired_config_and_environment(monkeypatch):
    baseline = GNNConfig(hidden_dim=64, num_layers=3, dropout=0.35, pooling="max", num_relations=17)
    structural = baseline.as_structural_only()
    assert baseline.input_dim == 773 and baseline.feature_mode == "combined"
    assert structural.model_dump() == baseline.model_dump() | {"feature_mode": "structural_only", "input_dim": 5}
    assert GNNConfig.model_validate_json(structural.model_dump_json()) == structural
    structural.validate_graph_schema()
    with pytest.raises(ValueError, match="semantic_dim"):
        structural.validate_graph_schema(semantic_dim=768)
    with pytest.raises(ValueError, match="num_relations"):
        structural.validate_graph_schema(add_reverse=True)
    monkeypatch.setenv("CODESENTINEL_GNN_FEATURE_MODE", "structural_only")
    monkeypatch.delenv("CODESENTINEL_GNN_INPUT_DIM", raising=False)
    assert GNNConfig.from_env().input_dim == 5


def test_reject_accidental_feature_changes():
    with pytest.raises(ValueError, match="input_dim"):
        GNNConfig(feature_mode="structural_only", input_dim=773)
    with pytest.raises(ValueError, match="feature_mode"):
        GNNConfig(feature_mode="typo")
    with pytest.raises(ValueError, match="semantic_dim"):
        GNNConfig().validate_graph_schema(semantic_dim=0)


@pytest.mark.parametrize("classifier", [GATv2Classifier, RGCNClassifier])
def test_classifier_without_embedding_cache(tmp_path, classifier):
    records = [
        GraphRecord(function_id=i, split="train", graph=extract_function(code, "c", i, coarsen=True).graph)
        for i, code in enumerate(["void f(){}", "int g(int x){ if (x) x++; return x; }"])
    ]
    folder = tmp_path / "train"
    write_graph_shards(records, folder, split="train")
    vocab = NodeTypeVocabulary.fit(records)
    config = GNNConfig(feature_mode="structural_only", hidden_dim=16, pooling="attention")
    dataset = LazyPyGDataset.from_config(folder, vocab, config, split="train", add_reverse=True)
    assert dataset.cache_path is None
    batch, = DataLoader(dataset, batch_size=2)
    assert batch.x.shape == (batch.num_nodes, 5)
    assert batch.x.dtype == torch.float32 and torch.isfinite(batch.x).all()
    model = classifier(config).eval()
    assert model.arch_config()["feature_mode"] == "structural_only"
    logits = model(batch)
    assert logits.shape == (2,) and logits.isfinite().all()
    logits.sum().backward()
    assert model.projection[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="cache_path"):
        LazyPyGDataset.from_config(folder, vocab, GNNConfig(), split="train")
    with pytest.raises(ValueError, match="missing embeddings"):
        to_pyg_data(records[0], None, vocab)
