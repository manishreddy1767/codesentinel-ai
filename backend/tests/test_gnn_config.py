"""Architecture validation without loading model weights or a dataset."""

import pytest
from pydantic import ValidationError

from backend.ml.models.gnn_config import GNNConfig


def test_default_graphcodebert_architecture():
    settings = GNNConfig()
    assert settings.input_dim == 773
    assert settings.num_relations == 34
    assert (settings.hidden_dim, settings.num_layers, settings.dropout) == (128, 2, 0.2)
    settings.validate_graph_schema()
    settings.validate_graph_schema(add_reverse=True)


def test_custom_architecture_round_trip_and_compatibility():
    settings = GNNConfig(input_dim=13, hidden_dim=64, num_relations=17, num_layers=3, dropout=0)
    assert GNNConfig.model_validate_json(settings.model_dump_json()) == settings
    settings.validate_graph_schema(semantic_dim=8)
    with pytest.raises(ValueError, match="input_dim"):
        settings.validate_graph_schema()
    with pytest.raises(ValueError, match="num_relations"):
        settings.validate_graph_schema(semantic_dim=8, add_reverse=True)
    with pytest.raises(ValueError, match="num_relations"):
        GNNConfig(num_relations=16).validate_graph_schema()


@pytest.mark.parametrize("field", ["input_dim", "hidden_dim", "num_relations", "num_layers"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_strict_positive_integers(field, value):
    with pytest.raises(ValidationError, match=field):
        GNNConfig(**{field: value})


@pytest.mark.parametrize("value", [-0.01, 1, 1.1, float("inf"), float("nan"), False, "0.5"])
def test_invalid_dropout(value):
    with pytest.raises(ValidationError, match="dropout"):
        GNNConfig(dropout=value)


def test_unknown_settings_and_mutation_rejected():
    with pytest.raises(ValidationError):
        GNNConfig(hidden_dims=64)
    settings = GNNConfig()
    with pytest.raises(ValidationError):
        settings.num_layers = 4


def test_environment_overrides_and_invalid_values(monkeypatch):
    custom = dict(input_dim=13, hidden_dim=32, num_relations=17, num_layers=4, dropout=0.35)
    for field, value in custom.items():
        monkeypatch.setenv(f"CODESENTINEL_GNN_{field.upper()}", str(value))
    assert GNNConfig.from_env() == GNNConfig(**custom)
    monkeypatch.setenv("CODESENTINEL_GNN_HIDDEN_DIM", "3.5")
    with pytest.raises(ValueError, match="CODESENTINEL_GNN_HIDDEN_DIM"):
        GNNConfig.from_env()
