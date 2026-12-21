"""Adapters for sharded graph and aligned hybrid training."""

import torch
from torch_geometric.data import Batch

from backend.ml import config
from backend.ml.graphs.pyg_dataset import LazyPyGDataset
from backend.ml.graphs.vocabulary import NodeTypeVocabulary
from backend.ml.models.gatv2_classifier import GATv2Classifier
from backend.ml.models.gnn_config import GNNConfig
from backend.ml.models.graphcodebert_dataset import GraphCodeBERTDataset
from backend.ml.models.hybrid_classifier import HybridClassifier
from backend.ml.models.hybrid_dataset import HybridDataset, make_hybrid_collate_fn
from backend.ml.models.rgcn_classifier import RGCNClassifier


def collate_graphs(items):
    graphs = Batch.from_data_list(items)
    targets = graphs.y.reshape(-1).float()
    return dict(graphs=graphs, targets=targets, num_chunks=torch.zeros_like(targets, dtype=torch.long))


def _metadata(dataset):
    if isinstance(dataset, HybridDataset):
        yield from dataset.training_metadata()
        return
    for i in range(len(dataset)):
        record = dataset.graph_record(i)
        graph = record.graph
        size = len(graph.nodes), len(graph.edges) * (2 if dataset.add_reverse else 1)
        yield record.function_id, int(graph.label), 0, size


class GraphTrainingDataset:
    """Index labels and sizes without materializing any cached node features."""

    def __init__(self, dataset):
        self.dataset = dataset
        if not len(dataset):
            raise ValueError("empty graph split")
        self.ids, self.targets, self.chunk_counts, self.sizes = zip(*_metadata(dataset), strict=False)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate function ID")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.dataset[index]

    def graph_size(self, index):
        return self.sizes[index]

    def sequence_width(self, index):
        return self.dataset.sequence_width(index)

    def class_counts(self):
        positives = sum(self.targets)
        return len(self) - positives, positives

    def pos_weight(self):
        negatives, positives = self.class_counts()
        return min(negatives / positives, config.MAX_POS_WEIGHT) if negatives and positives else 1.0

    def total_chunks(self):
        return None if None in self.chunk_counts else sum(self.chunk_counts)


def build_graph_training(args, encoder_options):
    settings = GNNConfig.from_env()
    if args.structural_only:
        settings = settings.as_structural_only()
    vocabulary = NodeTypeVocabulary.load(args.vocabulary or args.graph_dir / "node_types.json")
    hybrid = args.architecture == "hybrid"
    backbone = args.hybrid_gnn if hybrid else args.architecture
    gnn = GATv2Classifier(settings) if backbone == "gatv2" else RGCNClassifier(settings)
    model, collate = gnn, collate_graphs
    if hybrid:
        from transformers import AutoTokenizer

        from backend.ml.models.graphcodebert_classifier import HierarchicalGraphCodeBERTClassifier

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
        collate = make_hybrid_collate_fn(tokenizer)
        model = HybridClassifier(HierarchicalGraphCodeBERTClassifier(**encoder_options), gnn, args.dropout)

    def load(split):
        cache = args.embedding_cache
        if cache is not None and cache.is_dir():
            cache = cache / f"{split}.sqlite3"
        dataset = LazyPyGDataset.from_config(
            args.graph_dir / split, vocabulary, settings, split=split,
            cache_path=cache, add_reverse=args.add_reverse,
        )
        if hybrid:
            path = args.chunked_dir / f"primevul_{split}_chunked.jsonl"
            if split == "train" and args.train_file:
                path = args.train_file
            inputs = GraphCodeBERTDataset(path, tokenizer, split=split)
            dataset = HybridDataset(inputs, dataset, missing_graph=args.missing_graph)
        return GraphTrainingDataset(dataset)

    train, valid = load("train"), load("valid")
    if set(train.ids).intersection(valid.ids):
        raise ValueError("function ID shared between train and valid")
    return train, valid, collate, model
