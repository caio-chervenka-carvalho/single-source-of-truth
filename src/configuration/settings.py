"""Environment-backed application settings."""

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Repository-level settings shared by pipeline entry points."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="SST_", extra="ignore")

    environment: str = "development"
    log_level: str = "INFO"
    input_root: Path = Path("Processed")
    output_root: Path = Path("outputs")
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("SST_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_model: str = Field(
        default="gpt-4.1-mini",
        validation_alias=AliasChoices("SST_OPENAI_MODEL", "OPENAI_MODEL"),
    )
    openai_timeout_seconds: float | None = Field(
        default=60.0,
        gt=0,
        validation_alias=AliasChoices("SST_OPENAI_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"),
    )
    openai_provider_max_retries: int = Field(
        default=0,
        ge=0,
        validation_alias=AliasChoices(
            "SST_OPENAI_PROVIDER_MAX_RETRIES",
            "OPENAI_PROVIDER_MAX_RETRIES",
        ),
    )
    enable_ai_classification: bool = True
    classification_ai_max_retries: int = Field(default=1, ge=0)
    enable_ai_candidate_detection: bool = True
    candidate_detection_ai_max_retries: int = Field(default=2, ge=0)
    candidate_detection_artifact_root: Path = Path("artifacts/l4_candidate_detection")
    enable_ai_primary_support_boundary_detection: bool = True
    primary_support_boundary_ai_max_retries: int = Field(default=2, ge=0)
    primary_support_boundary_artifact_root: Path = Path(
        "artifacts/primary_support_boundary_detection"
    )
    enable_ai_support_context_and_l4_planning: bool = True
    support_context_and_l4_planning_ai_max_retries: int = Field(default=2, ge=0)
    support_context_and_l4_planning_artifact_root: Path = Path(
        "artifacts/support_context_and_l4_generation_plan"
    )
    enable_ai_normalized_l4_generation: bool = True
    normalized_l4_generation_ai_max_retries: int = Field(default=2, ge=0)
    normalized_l4_generation_repair_max_retries: int = Field(default=1, ge=0)
    normalized_l4_generation_openai_timeout_seconds: float | None = Field(
        default=240.0,
        gt=0,
        validation_alias=AliasChoices(
            "SST_NORMALIZED_L4_GENERATION_OPENAI_TIMEOUT_SECONDS",
            "NORMALIZED_L4_GENERATION_OPENAI_TIMEOUT_SECONDS",
        ),
    )
    normalized_l4_generation_artifact_root: Path = Path(
        "artifacts/normalized_l4_generation"
    )
    docx_template_rendering_artifact_root: Path = Path(
        "artifacts/docx_template_rendering"
    )
