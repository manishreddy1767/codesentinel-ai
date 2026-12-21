from pydantic import BaseModel, Field


class CPGNode(BaseModel):
    id: int
    type: str
    graph_type: str
    start_line: int | None = None
    end_line: int | None = None


class Vulnerability(BaseModel):
    type: str
    severity: str
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
    )
    title: str | None = None
    description: str | None = None
    recommendation: str | None = None
    cwe: str | None = None
    line: int | None = None
    code: str | None = None
    function: str | None = None
    sink: str | None = None
    cpg_nodes: list[CPGNode] = []


class SecurityRisk(BaseModel):
    security_score: int = Field(
        ...,
        ge=0,
        le=100,
    )
    risk_level: str
    severity_counts: dict[str, int]


class MLFunctionSpan(BaseModel):
    name: str | None = None
    start_line: int
    end_line: int


class UnscoredFunction(MLFunctionSpan):
    reason: str


class MLFunctionScore(MLFunctionSpan):
    score: float = Field(..., ge=0.0, le=1.0)
    threshold_margin: float | None = None
    flagged: bool
    truncated: bool = False


class MLPrediction(BaseModel):
    """Optional function scores. These never change the static security risk."""

    available: bool
    scope: str = "function"
    unscored: list[UnscoredFunction] = Field(default_factory=list)
    functions_limited: int = 0
    unsupported_language: bool = False
    reason: str | None = None
    language: str | None = None
    threshold: float | None = None
    max_score: float | None = None
    flagged: bool | None = None
    flagged_count: int | None = None
    functions: list[MLFunctionScore] = []
    functions_skipped: int = 0
    functions_truncated: int = 0
    model: dict | None = None
    note: str | None = None


class AnalyzeResponse(BaseModel):
    analysis_id: str
    filename: str | None = None
    language: str
    capabilities: dict | None = None

    security_risk: SecurityRisk

    vulnerability_summary: dict

    vulnerabilities: list[Vulnerability]

    cpg_metadata: dict

    # None for analyses that did not request ML scoring (repository uploads,
    # and results stored before the model was wired in).
    ml_prediction: MLPrediction | None = None

    # Set when the result has been persisted. `stored` is False if the
    # analysis succeeded but could not be saved; the findings are still valid.
    created_at: str | None = None
    stored: bool | None = None
