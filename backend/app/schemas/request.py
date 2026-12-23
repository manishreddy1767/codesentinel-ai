from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.language_registry import SUPPORTED_LANGUAGES, normalize_language


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        ...,
        min_length=1,
        max_length=1_000_000,
        description="Source code to analyze (maximum 1 MB)",
    )

    language: str = Field(
        ...,
        description="Registered language or auto to infer from filename and source",
    )

    filename: str | None = Field(
        default=None,
        max_length=255,
        description="Optional source filename",
    )

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str):

        language = normalize_language(value)

        if language != "auto" and language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                "Unsupported language. Supported languages are: "
                + ", ".join(sorted(SUPPORTED_LANGUAGES))
                + "."
            )

        return language
