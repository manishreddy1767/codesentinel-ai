"""Validated architecture settings for graph models consuming PyG function data."""

import os
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from backend.ml.graphs.features import NodeFeatures
from backend.ml.graphs.relations import RELATION_IDS, REVERSE_RELATION_IDS

_STRUCTURAL_DIM = len(NodeFeatures._fields)


class GNNConfig(BaseModel):
    """A shared hidden width for all message-passing layers.

    Defaults cover GraphCodeBERT plus the structural columns in to_pyg_data
    and the full forward/reverse relation vocabulary. Custom dimensions can
    be checked against the intended dataset with validate_graph_schema().
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", validate_default=True)

    feature_mode: Literal["combined", "structural_only"] = "combined"
    input_dim: PositiveInt = Field(
        default_factory=lambda fields: _STRUCTURAL_DIM + (0 if fields["feature_mode"] == "structural_only" else 768)
    )
    hidden_dim: PositiveInt = 128
    num_relations: PositiveInt = len(RELATION_IDS) + len(REVERSE_RELATION_IDS)
    num_layers: PositiveInt = 2
    dropout: float = Field(default=0.2, ge=0, lt=1, allow_inf_nan=False)
    pooling: Literal["mean", "max", "attention"] = "mean"

    @model_validator(mode="after")
    def check_structural_width(self) -> Self:
        if self.feature_mode == "structural_only" and self.input_dim != _STRUCTURAL_DIM:
            raise ValueError(f"structural_only requires input_dim={_STRUCTURAL_DIM}")
        return self

    def as_structural_only(self) -> Self:
        """Drop only semantic inputs while preserving all other architecture settings."""
        return type(self)(**self.model_dump(exclude={"input_dim", "feature_mode"}), feature_mode="structural_only")

    @classmethod
    def from_env(cls) -> Self:
        """Read CODESENTINEL_GNN_<FIELD>, e.g. CODESENTINEL_GNN_HIDDEN_DIM."""
        values = {}
        for field in cls.model_fields:
            key = f"CODESENTINEL_GNN_{field.upper()}"
            if key in os.environ:
                if field in {"pooling", "feature_mode"}:
                    values[field] = os.environ[key]
                    continue
                try:
                    values[field] = (float if field == "dropout" else int)(os.environ[key])
                except ValueError as exc:
                    raise ValueError(f"invalid numeric setting for {key}") from exc
        return cls(**values)

    def validate_graph_schema(self, *, semantic_dim: int | None = None, add_reverse: bool = False) -> None:
        """Check feature width and capacity for every enabled edge ID."""
        structural = self.feature_mode == "structural_only"
        if semantic_dim is None:
            semantic_dim = 0 if structural else 768
        if type(semantic_dim) is not int or (semantic_dim != 0 if structural else semantic_dim < 1):
            raise ValueError(f"invalid semantic_dim for {self.feature_mode}")
        width = semantic_dim + _STRUCTURAL_DIM
        if self.input_dim != width:
            raise ValueError(f"input_dim={self.input_dim} does not match graph feature width {width}")
        highest = max(RELATION_IDS.values())
        if add_reverse:
            highest = max(highest, max(REVERSE_RELATION_IDS.values()))
        if self.num_relations <= highest:
            raise ValueError(f"num_relations={self.num_relations} cannot represent relation ID {highest}")
