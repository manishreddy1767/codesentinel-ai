"""Validated, tensor-independent graph records for one source function."""

from enum import IntEnum, StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    computed_field,
    field_validator,
    model_validator,
)

NodeId = Annotated[int, Field(strict=True, ge=0)]
FunctionId = StrictInt | Annotated[StrictStr, Field(pattern=r"\S")]
Split = Literal["train", "valid", "test"]
MaskedAnnotation = Literal[
    "noinline", "av_always_inline", "av_unused", "__user", "DLLEXPORT", "DLLCALL",
    "__init", "__exit", "av_cold", "R_API", "MONGO_EXPORT", "DLLIMPORT",
]
ByteOffset = Annotated[int, Field(strict=True, ge=0)]
LineNumber = Annotated[int, Field(strict=True, ge=1)]


class FunctionLabel(IntEnum):
    BENIGN = 0
    VULNERABLE = 1


class NodeType(StrEnum):
    AST = "AST"
    CFG = "CFG"
    DFG = "DFG"


class EdgeType(StrEnum):
    AST = "AST"
    CFG = "CFG"
    CFG_TRUE = "CFG_TRUE"
    CFG_FALSE = "CFG_FALSE"
    CFG_LOOP_BACK = "CFG_LOOP_BACK"
    CFG_BREAK = "CFG_BREAK"
    CFG_CONTINUE = "CFG_CONTINUE"
    CFG_RETURN = "CFG_RETURN"
    CFG_THROW = "CFG_THROW"
    CFG_EXCEPTION = "CFG_EXCEPTION"
    CFG_CASE = "CFG_CASE"
    CFG_DEFAULT = "CFG_DEFAULT"
    CFG_FALLTHROUGH = "CFG_FALLTHROUGH"
    CFG_GOTO = "CFG_GOTO"
    DEF_USE = "DEF_USE"
    AST_CFG = "AST_CFG"
    AST_DFG = "AST_DFG"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceSpan(_Record):
    """Half-open UTF-8 byte offsets and one-based Tree-sitter source lines."""

    start_byte: ByteOffset
    end_byte: ByteOffset
    start_line: LineNumber
    end_line: LineNumber

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end_byte < self.start_byte or self.end_line < self.start_line:
            raise ValueError("source span ends before it starts")
        return self


_SYNTHETIC_CFG_TYPES = {
    "FUNCTION_EXIT", "MODULE_EXIT", "IF_MERGE", "TRY_MERGE",
    "SWITCH_EXIT", "WHILE_EXIT", "DO_EXIT", "FOR_EXIT",
}


class GraphNode(_Record):
    """Graph family plus the original grammar or analysis node type."""

    id: NodeId
    graph_type: NodeType
    type: str = Field(min_length=1)
    span: SourceSpan | None = None

    @model_validator(mode="after")
    def validate_node(self) -> Self:
        if not self.type.strip():
            raise ValueError("node type cannot be blank")
        if self.span is None and (self.graph_type != NodeType.CFG or self.type not in _SYNTHETIC_CFG_TYPES):
            raise ValueError("only synthetic CFG nodes may omit their source span")
        if self.graph_type == NodeType.DFG and self.type not in {"DEF", "USE"}:
            raise ValueError("DFG node type must be DEF or USE")
        return self


class GraphEdge(_Record):
    """Directed relation between IDs in the same function graph."""

    source: NodeId
    target: NodeId
    type: EdgeType


_ENDPOINTS = {
    **{kind: (NodeType.CFG, NodeType.CFG) for kind in EdgeType if kind.startswith("CFG")},
    EdgeType.AST: (NodeType.AST, NodeType.AST),
    EdgeType.AST_CFG: (NodeType.AST, NodeType.CFG),
    EdgeType.AST_DFG: (NodeType.AST, NodeType.DFG),
    EdgeType.DEF_USE: (NodeType.DFG, NodeType.DFG),
}


class FunctionGraph(_Record):
    """One binary label per function. IDs need only be unique within this graph."""

    label: FunctionLabel = Field(validation_alias=AliasChoices("label", "target"))
    nodes: tuple[GraphNode, ...] = Field(min_length=1)
    edges: tuple[GraphEdge, ...] = ()

    @field_validator("label", mode="before")
    @classmethod
    def binary_label(cls, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("function label must be an integer 0 or 1")
        return value

    @model_validator(mode="after")
    def validate_links(self) -> Self:
        by_id = {node.id: node for node in self.nodes}
        if len(by_id) != len(self.nodes):
            raise ValueError("duplicate node ID")
        for edge in self.edges:
            if edge.source not in by_id or edge.target not in by_id:
                raise ValueError(f"{edge.type} references an unknown node ID")
            source, target = by_id[edge.source], by_id[edge.target]
            expected = _ENDPOINTS[edge.type]
            if (source.graph_type, target.graph_type) != expected:
                raise ValueError(f"incompatible endpoints for {edge.type}")
            if edge.type == EdgeType.DEF_USE and (source.type, target.type) != ("DEF", "USE"):
                raise ValueError("DEF_USE must point from DEF to USE")
        return self


class GraphLimits(BaseModel):
    """Conservative starting limits for small GPU batches, not a VRAM guarantee."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    max_nodes: int = Field(default=512, ge=1)
    max_edges: int = Field(default=2048, ge=0)


class PruningReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    limits: GraphLimits
    original_nodes: int
    original_edges: int
    kept_nodes: int
    kept_edges: int

    @computed_field
    @property
    def dropped_nodes(self) -> int:
        return self.original_nodes - self.kept_nodes

    @computed_field
    @property
    def dropped_edges(self) -> int:
        return self.original_edges - self.kept_edges

    @computed_field
    @property
    def truncated(self) -> bool:
        return self.original_nodes != self.kept_nodes or self.original_edges != self.kept_edges


class LanguageMetadata(_Record):
    """Parser provenance outside the model input and graph fingerprint."""

    grammar: str = Field(min_length=1)
    function_type: str = Field(min_length=1)
    data_flow: Literal["source_order", "reaching_definitions"]


class GraphRecord(_Record):
    """Dataset identity and partition for a labelled function graph.

    Node IDs are local to the graph. Function IDs retain their source type,
    so integer 7 and the string "007" remain distinct through serialization.
    """

    function_id: FunctionId = Field(validation_alias=AliasChoices("function_id", "idx"))
    split: Split
    graph: FunctionGraph
    language: str | None = Field(default=None, pattern=r"\S")
    line: LineNumber | None = None
    pruning: PruningReport | None = None
    masked_annotations: tuple[MaskedAnnotation, ...] = ()
    language_metadata: LanguageMetadata | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def check_language_metadata(self) -> Self:
        meta = self.language_metadata
        if meta is None:
            return self
        from backend.app.language_registry import LANGUAGES

        spec = LANGUAGES.get(self.language)
        if spec is None:
            raise ValueError("language metadata requires a registered canonical language")
        grammars = (spec.grammar, *spec.variants.values())
        if (meta.grammar not in {".".join(g) for g in grammars}
                or meta.function_type not in spec.graph_functions
                or (meta.data_flow != spec.data_flow and (spec.c_family or meta.data_flow != "source_order"))):
            raise ValueError("inconsistent graph language metadata")
        if self.masked_annotations and self.language not in ("c", "cpp"):
            raise ValueError("annotation masking is restricted to C/C++")
        return self
