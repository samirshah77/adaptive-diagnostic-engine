"""
Session service — manages the full adaptive testing lifecycle.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from bson import ObjectId
from loguru import logger

from app.core.config import settings
from app.core.database import get_db
from app.models.schemas import (
    UserSessionDB, ResponseRecord, SessionSummary, TopicStats,
)
from app.services.irt import (
    ItemParams, AbilityEstimate, update_ability,
    item_information, should_stop,
)

COL = "user_sessions"


def _hydrate(doc: dict) -> UserSessionDB:
    doc["_id"] = str(doc["_id"])
    return UserSessionDB(**doc)


async def create_session(student_name: str) -> UserSessionDB:
    db = get_db()
    session = UserSessionDB(student_name=student_name)
    result = await db[COL].insert_one(session.model_dump(by_alias=True, exclude={"id"}))
    session.id = str(result.inserted_id)
    logger.info("Session created | session_id={sid} student={student}", sid=session.id, student=student_name)
    return session


async def get_session(session_id: str) -> UserSessionDB | None:
    db = get_db()
    doc = await db[COL].find_one({"_id": ObjectId(session_id)})
    return _hydrate(doc) if doc else None


async def record_response(
    session: UserSessionDB,
    question_id: str,
    topic: str,
    difficulty: float,
    irt_a: float,
    irt_b: float,
    irt_c: float,
    is_correct: bool,
) -> UserSessionDB:
    """
    Core adaptive update cycle:
      1. Append response to history
      2. Re-estimate ability (EAP or MLE depending on n)
      3. Evaluate stopping criteria
      4. Persist updated session atomically
    """
    theta_before = session.theta

    # Build full response history for estimation
    history: list[tuple[ItemParams, bool]] = [
        (ItemParams(a=r.irt_a, b=r.irt_b, c=r.irt_c), r.is_correct)
        for r in session.responses
    ]
    new_item = ItemParams(a=irt_a, b=irt_b, c=irt_c)
    history.append((new_item, is_correct))

    estimate: AbilityEstimate = update_ability(history)
    info_contrib = item_information(estimate.theta, new_item)

    record = ResponseRecord(
        question_id=question_id,
        topic=topic,
        difficulty=difficulty,
        irt_a=irt_a,
        irt_b=irt_b,
        irt_c=irt_c,
        is_correct=is_correct,
        theta_before=theta_before,
        theta_after=estimate.theta,
        se_after=estimate.se,
        info_contributed=info_contrib,
        estimation_method=estimate.method,
    )

    session.responses.append(record)
    session.theta = estimate.theta
    session.theta_se = estimate.se
    session.theta_history.append(estimate.theta)
    session.test_information = estimate.info
    session.questions_answered += 1
    session.topic_counts[topic] = session.topic_counts.get(topic, 0) + 1

    # Evaluate stopping criteria
    decision = should_stop(
        n_answered=session.questions_answered,
        se=estimate.se,
        theta_history=session.theta_history,
    )
    if decision.stop:
        session.is_complete = True
        session.stop_reason = decision.reason
        session.completed_at = datetime.now(timezone.utc)
        logger.info(
            "Session complete | session_id={sid} theta={theta} se={se} reason={reason} n={n}",
            sid=session.id,
            theta=round(estimate.theta, 3),
            se=round(estimate.se, 3),
            reason=decision.reason,
            n=session.questions_answered,
        )

    # Persist
    db = get_db()
    await db[COL].replace_one(
        {"_id": ObjectId(session.id)},
        session.model_dump(by_alias=True, exclude={"id"}),
    )
    return session


async def save_study_plan(session_id: str, plan: str) -> None:
    db = get_db()
    await db[COL].update_one(
        {"_id": ObjectId(session_id)},
        {"$set": {"study_plan": plan}},
    )


# ── Summary building ──────────────────────────────────────────────────────────

_ABILITY_LABELS = [
    (-2.0, "well below average"),
    (-1.0, "below average"),
    (0.0,  "low average"),
    (0.5,  "average"),
    (1.0,  "above average"),
    (2.0,  "high"),
    (float("inf"), "exceptional"),
]


def _ability_label(theta: float) -> str:
    for cutoff, label in _ABILITY_LABELS:
        if theta < cutoff:
            return label
    return "exceptional"


def _normal_cdf(x: float) -> float:
    """Approximation of the standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def build_summary(session: UserSessionDB) -> SessionSummary:
    correct = sum(1 for r in session.responses if r.is_correct)
    n = session.questions_answered
    accuracy = correct / n if n else 0.0

    # Per-topic statistics
    topic_stats: dict[str, dict] = {}
    for r in session.responses:
        t = r.topic
        if t not in topic_stats:
            topic_stats[t] = {"attempted": 0, "correct": 0, "diff_sum": 0.0}
        topic_stats[t]["attempted"] += 1
        topic_stats[t]["correct"] += int(r.is_correct)
        topic_stats[t]["diff_sum"] += r.difficulty

    topic_breakdown: dict[str, TopicStats] = {}
    for topic, s in topic_stats.items():
        att = s["attempted"]
        topic_breakdown[topic] = TopicStats(
            attempted=att,
            correct=s["correct"],
            accuracy=round(s["correct"] / att, 3),
            avg_difficulty=round(s["diff_sum"] / att, 3),
            deficit_from_target=round(
                settings.CONTENT_WEIGHTS.get(topic, 0.0) - (att / n if n else 0.0), 3
            ),
        )

    percentile = round(_normal_cdf(session.theta) * 100, 1)

    return SessionSummary(
        session_id=session.id,
        student_name=session.student_name,
        final_theta=round(session.theta, 4),
        final_se=round(session.theta_se, 4),
        ability_label=_ability_label(session.theta),
        ability_percentile=percentile,
        questions_answered=n,
        correct_count=correct,
        accuracy=round(accuracy, 3),
        test_information=round(session.test_information, 4),
        topic_breakdown=topic_breakdown,
        theta_trajectory=session.theta_history,
        stop_reason=session.stop_reason,
        is_complete=session.is_complete,
        study_plan=session.study_plan,
    )
