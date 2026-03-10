"""
Configuration — single source of truth for all settings.
All values are overridable via environment variables or a .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # ── Service ────────────────────────────────────────────────────────────
    APP_NAME: str = "Adaptive Diagnostic Engine"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── MongoDB ────────────────────────────────────────────────────────────
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "adaptive_engine"

    # ── Anthropic ──────────────────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-sonnet-4-20250514"

    # ── IRT / CAT ──────────────────────────────────────────────────────────
    # IRT model: "1PL" | "3PL"
    IRT_MODEL: str = "3PL"

    # EAP quadrature grid
    EAP_THETA_MIN: float = -4.0
    EAP_THETA_MAX: float = 4.0
    EAP_QUADRATURE_POINTS: int = 61          # Odd → includes 0

    # Prior: N(0, 1) — standard for educational testing
    EAP_PRIOR_MEAN: float = 0.0
    EAP_PRIOR_SD: float = 1.0

    # Item selection
    SELECTION_METHOD: str = "MFI"            # "MFI" | "RANDOM" | "WEIGHTED_MFI"
    ITEM_EXPOSURE_MAX_RATE: float = 0.40     # Sympson-Hetter exposure cap (40%)

    # Content balancing — target proportions (must sum to 1.0)
    CONTENT_WEIGHTS: dict[str, float] = {
        "Algebra": 0.18,
        "Geometry": 0.14,
        "Arithmetic": 0.14,
        "Data Analysis": 0.14,
        "Vocabulary": 0.14,
        "Reading Comprehension": 0.13,
        "Critical Reasoning": 0.13,
    }

    # Stopping criteria
    MAX_ITEMS: int = 10
    MIN_ITEMS: int = 5                       # Never stop before this
    SE_STOP_THRESHOLD: float = 0.30          # Stop when SE(θ) < 0.30
    ABILITY_CHANGE_THRESHOLD: float = 0.05  # Stop when |Δθ| < 0.05 for 3 consecutive items

    # ── Rate limiting ──────────────────────────────────────────────────────
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SECONDS: int = 60


settings = Settings()
