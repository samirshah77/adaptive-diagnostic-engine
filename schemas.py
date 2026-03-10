"""
Pydantic v2 schemas — documents exactly mirror MongoDB collections.
All ObjectId fields serialise as plain strings for JSON.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any

from bson import ObjectId
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict


# ── ObjectId coercion ──────────────────────────────────────────────────────

class PyObjectId(str):
    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v: Any) -> str:
        if isinstance(v, ObjectId):
            return str(v)
        if ObjectId.is_valid(str(v)):
            return str(v)
        raise ValueError(f"Not a valid ObjectId: {v!r}")


# ── Domain enums ───────────────────────────────────────────────────────────

class Topic(str, Enum):
    ALGEBRA              = "Algebra"
    GEOMETRY             = "Geometry"
    ARITHMETIC           = "Arithmetic"
    DATA_ANALYSIS        = "Data Analysis"
    VOCABULARY           = "Vocabulary"
    READING_COMPREHENSION = "Reading Comprehension"
    CRITICAL_REASONING   = "Critical Reasoning"


class IRTModel(str, Enum):
    ONE_PL  = "1PL"
    THREE_PL = "3PL"


# ── Question ───────────────────────────────────────────────────────────────

class QuestionDB(BaseModel):
    """MongoDB `questions` document schema."""
    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)

    id: PyObjectId | None = Field(default=None, alias="_id")

    # Content
    text: str
    options: dict[str, str]        # {"A": "...", "B": "...", "C": "...", "D": "..."}
    correct_answer: str
    explanation: str = ""
    topic: Topic
    tags: list[str] = []

    # IRT calibration parameters (3PL)
    difficulty: float = Field(..., ge=0.1, le=1.0)     # Normalised 0–1 scale
    irt_a: float = Field(default=1.0, ge=0.1)          # Discrimination
    irt_b: float = Field(...)                           # Difficulty (logit)
    irt_c: float = Field(default=0.25, ge=0.0, lt=1.0) # Pseudo-guessing

    # Exposure tracking
    exposure_count: int = 0
    total_administrations: int = 0

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class QuestionPublic(BaseModel):
    """Sanitised question sent to the student (no correct_answer, no IRT params)."""
    id: str
    text: str
    options: dict[str, str]
    topic: str
    tags: list[str]
    question_number: int
    max_questions: int


# ── Response record ────────────────────────────────────────────────────────

class ResponseRecord(BaseModel):
    question_id: str
    topic: str
    difficulty: float
    irt_a: float
    irt_b: float
    irt_c: float
    is_correct: bool
    theta_before: float
    theta_after: float
    se_after: float
    info_contributed: float
    estimation_method: str         # "EAP" | "MLE"
    answered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Session ────────────────────────────────────────────────────────────────

class UserSessionDB(BaseModel):
    """MongoDB `user_sessions` document schema."""
    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)

    id: PyObjectId | None = Field(default=None, alias="_id")
    student_name: str

    # Adaptive state
    theta: float = 0.0             # Current ability estimate
    theta_se: float = 99.0         # Standard error
    theta_history: list[float] = []
    test_information: float = 0.0  # Accumulated test information

    # Content tracking
    topic_counts: dict[str, int] = {}   # {topic: n_answered_in_session}

    # Progress
    questions_answered: int = 0
    responses: list[ResponseRecord] = []
    stop_reason: str | None = None
    is_complete: bool = False
    study_plan: str | None = None

    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


# ── Request / Response DTOs ────────────────────────────────────────────────

class StartSessionRequest(BaseModel):
    student_name: str = Field(..., min_length=1, max_length=100, examples=["Alice"])


class StartSessionResponse(BaseModel):
    session_id: str
    student_name: str
    max_questions: int
    message: str


class NextQuestionResponse(BaseModel):
    question: QuestionPublic
    current_theta: float
    current_se: float
    session_id: str


class SubmitAnswerRequest(BaseModel):
    session_id: str
    question_id: str
    selected_answer: str

    @field_validator("selected_answer")
    @classmethod
    def normalise_answer(cls, v: str) -> str:
        return v.strip().upper()


class SubmitAnswerResponse(BaseModel):
    is_correct: bool
    correct_answer: str
    explanation: str
    updated_theta: float
    updated_se: float
    test_information: float
    questions_remaining: int
    session_complete: bool
    stop_reason: str | None
    message: str


class TopicStats(BaseModel):
    attempted: int
    correct: int
    accuracy: float
    avg_difficulty: float
    deficit_from_target: float     # How much more coverage this topic needs


class SessionSummary(BaseModel):
    session_id: str
    student_name: str
    final_theta: float
    final_se: float
    ability_label: str             # Human-readable: "above average", etc.
    ability_percentile: float      # Approx percentile assuming N(0,1) population
    questions_answered: int
    correct_count: int
    accuracy: float
    test_information: float
    topic_breakdown: dict[str, TopicStats]
    theta_trajectory: list[float]  # θ after each item
    stop_reason: str | None
    is_complete: bool
    study_plan: str | None


class SeedResponse(BaseModel):
    inserted: int
    skipped: int
    total_in_db: int
    message: str
