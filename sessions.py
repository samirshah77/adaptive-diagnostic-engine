"""
Session routes — the core adaptive testing loop.

Flow:
  POST   /sessions                      → create session, get session_id
  GET    /sessions/{id}/next-question   → get next IRT-selected question
  POST   /sessions/submit-answer        → submit answer, trigger ability update
  GET    /sessions/{id}/summary         → full performance summary
  POST   /sessions/{id}/generate-plan   → AI-powered personalised study plan
"""
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.core.config import settings
from app.models.schemas import (
    StartSessionRequest, StartSessionResponse,
    NextQuestionResponse, SubmitAnswerRequest, SubmitAnswerResponse,
    SessionSummary,
)
from app.services import session_service, question_service
from app.services.ai_insights import generate_study_plan

router = APIRouter(prefix="/sessions", tags=["Adaptive Session"])


@router.post(
    "",
    response_model=StartSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new adaptive test session",
)
async def start_session(body: StartSessionRequest):
    session = await session_service.create_session(body.student_name)
    return StartSessionResponse(
        session_id=session.id,
        student_name=session.student_name,
        max_questions=settings.MAX_ITEMS,
        message=(
            f"Session started! You will answer up to {settings.MAX_ITEMS} questions. "
            "The test adapts to your ability in real time."
        ),
    )


@router.get(
    "/{session_id}/next-question",
    response_model=NextQuestionResponse,
    summary="Fetch the next IRT-selected question (CC-MFI)",
)
async def next_question(session_id: str):
    session = await session_service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.is_complete:
        raise HTTPException(
            status_code=409,
            detail="Session complete. Call GET /sessions/{id}/summary.",
        )

    answered_ids = {r.question_id for r in session.responses}
    question = await question_service.get_next_question(
        theta=session.theta,
        answered_ids=answered_ids,
        topic_counts=session.topic_counts,
        total_answered=session.questions_answered,
    )

    if not question:
        raise HTTPException(status_code=404, detail="No suitable question available.")

    return NextQuestionResponse(
        question=question_service.to_public(
            question,
            question_number=session.questions_answered + 1,
            max_questions=settings.MAX_ITEMS,
        ),
        current_theta=round(session.theta, 4),
        current_se=round(session.theta_se, 4),
        session_id=session_id,
    )


@router.post(
    "/submit-answer",
    response_model=SubmitAnswerResponse,
    summary="Submit an answer — triggers IRT ability update",
)
async def submit_answer(body: SubmitAnswerRequest):
    session = await session_service.get_session(body.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.is_complete:
        raise HTTPException(status_code=409, detail="Session is already complete.")

    # Validate this question hasn't been answered
    answered_ids = {r.question_id for r in session.responses}
    if body.question_id in answered_ids:
        raise HTTPException(status_code=400, detail="This question was already answered.")

    question = await question_service.get_by_id(body.question_id)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found.")

    is_correct = body.selected_answer == question.correct_answer

    updated = await session_service.record_response(
        session=session,
        question_id=body.question_id,
        topic=question.topic.value,
        difficulty=question.difficulty,
        irt_a=question.irt_a,
        irt_b=question.irt_b,
        irt_c=question.irt_c,
        is_correct=is_correct,
    )

    remaining = max(0, settings.MAX_ITEMS - updated.questions_answered)

    return SubmitAnswerResponse(
        is_correct=is_correct,
        correct_answer=question.correct_answer,
        explanation=question.explanation,
        updated_theta=round(updated.theta, 4),
        updated_se=round(updated.theta_se, 4),
        test_information=round(updated.test_information, 4),
        questions_remaining=remaining,
        session_complete=updated.is_complete,
        stop_reason=updated.stop_reason,
        message="Correct! The next question will be harder." if is_correct
                else "Incorrect. The next question will be more manageable.",
    )


@router.get(
    "/{session_id}/summary",
    response_model=SessionSummary,
    summary="Full session summary with topic breakdown and θ trajectory",
)
async def session_summary(session_id: str):
    session = await session_service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session_service.build_summary(session)


@router.post(
    "/{session_id}/generate-plan",
    summary="Generate AI-powered personalised 3-step study plan",
)
async def generate_plan(session_id: str):
    session = await session_service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if not session.is_complete:
        raise HTTPException(
            status_code=400,
            detail="Complete the session before generating a study plan.",
        )
    if session.study_plan:
        return {"session_id": session_id, "study_plan": session.study_plan, "cached": True}

    plan = await generate_study_plan(session)
    await session_service.save_study_plan(session_id, plan)

    return {"session_id": session_id, "study_plan": plan, "cached": False}
