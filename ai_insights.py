"""
AI Insights — generate a personalised, data-driven 3-step study plan
using the Anthropic Messages API (async).
"""
from __future__ import annotations

import math
import anthropic
from loguru import logger

from app.core.config import settings
from app.models.schemas import UserSessionDB, SessionSummary
from app.services.session_service import build_summary


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _build_prompt(session: UserSessionDB, summary: SessionSummary) -> str:
    """
    Craft a rich, structured prompt with every relevant metric so Claude
    can generate a precisely targeted, actionable study plan.
    """
    # Weak / strong topics
    weak   = [(t, s) for t, s in summary.topic_breakdown.items() if s.accuracy < 0.50]
    medium = [(t, s) for t, s in summary.topic_breakdown.items() if 0.50 <= s.accuracy < 0.75]
    strong = [(t, s) for t, s in summary.topic_breakdown.items() if s.accuracy >= 0.75]

    weak_str   = ", ".join(f"{t} ({s.accuracy*100:.0f}%)" for t, s in weak)   or "none"
    medium_str = ", ".join(f"{t} ({s.accuracy*100:.0f}%)" for t, s in medium) or "none"
    strong_str = ", ".join(f"{t} ({s.accuracy*100:.0f}%)" for t, s in strong) or "none"

    # θ trajectory — detect patterns
    traj = session.theta_history
    theta_trend = ""
    if len(traj) >= 4:
        first_half = sum(traj[: len(traj) // 2]) / (len(traj) // 2)
        second_half = sum(traj[len(traj) // 2 :]) / (len(traj) - len(traj) // 2)
        delta = second_half - first_half
        if delta > 0.3:
            theta_trend = "improving throughout the test"
        elif delta < -0.3:
            theta_trend = "declining — fatigue or topic shift likely"
        else:
            theta_trend = "stable"

    # Topics the student hasn't seen yet
    all_topics = set(settings.CONTENT_WEIGHTS.keys())
    seen_topics = set(summary.topic_breakdown.keys())
    unseen = all_topics - seen_topics

    # Hardest question attempted
    hardest = max(session.responses, key=lambda r: r.difficulty, default=None)
    easiest_wrong = next(
        (r for r in sorted(session.responses, key=lambda r: r.difficulty)
         if not r.is_correct),
        None,
    )

    prompt = f"""You are Dr. Aria Chen, a world-class GRE psychometrician and learning scientist.
A student has just completed a Computerised Adaptive Test (CAT) using Item Response Theory.

══════════════ PSYCHOMETRIC REPORT ══════════════
Student: {session.student_name}
IRT Ability θ: {summary.final_theta:.3f}  (SE = {summary.final_se:.3f})
Ability label: {summary.ability_label}  (~{summary.ability_percentile:.0f}th percentile vs. test-taking population)
Measurement precision: {"high" if summary.final_se < 0.35 else "moderate" if summary.final_se < 0.55 else "low"}
Test information: {summary.test_information:.3f}

Performance:
  Questions answered:  {summary.questions_answered}
  Correct:             {summary.correct_count}  ({summary.accuracy*100:.0f}%)
  Stop reason:         {summary.stop_reason or "max items"}
  θ trend:             {theta_trend or "N/A"}

Topic accuracy (weak → strong):
  Weak   (<50%):  {weak_str}
  Medium (50–74%): {medium_str}
  Strong (≥75%):  {strong_str}
  Unseen topics:  {", ".join(unseen) if unseen else "none — full coverage"}

Hardest question attempted: difficulty={hardest.difficulty:.2f}, correct={hardest.is_correct}
Easiest question answered incorrectly: difficulty={easiest_wrong.difficulty:.2f if easiest_wrong else "N/A"}

Per-topic detail:
""" + "\n".join(
        f"  {topic}: {s.attempted} items | {s.correct} correct | "
        f"avg difficulty {s.avg_difficulty:.2f} | accuracy {s.accuracy*100:.0f}%"
        for topic, s in summary.topic_breakdown.items()
    ) + f"""

══════════════ YOUR TASK ══════════════
Write a personalised, evidence-based 3-Step GRE Study Plan for this student.

Rules:
• Each step must target a SPECIFIC weakness identified in the data above.
• Include concrete, named resources (e.g. Manhattan Prep 5lb, ETS Official Guide, Khan Academy, Magoosh).
• Include a measurable 2-week goal with a numeric target.
• If the student has unseen topics, one step MUST address this gap.
• Tone: encouraging, expert, direct. No fluff.

Output format (strict — no extra text outside this structure):
STEP 1 — [Short descriptive title]
[3–4 sentences of specific, actionable advice]
📌 2-Week Goal: [Specific measurable target]

STEP 2 — [Short descriptive title]
[3–4 sentences of specific, actionable advice]
📌 2-Week Goal: [Specific measurable target]

STEP 3 — [Short descriptive title]
[3–4 sentences of specific, actionable advice]
📌 2-Week Goal: [Specific measurable target]"""

    return prompt


async def generate_study_plan(session: UserSessionDB) -> str:
    """
    Async Anthropic API call. Returns structured study plan text.
    Graceful fallback if API key is absent or call fails.
    """
    summary = build_summary(session)

    if not settings.ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY not configured — returning fallback plan")
        return _fallback_plan(summary)

    prompt = _build_prompt(session, summary)

    try:
        client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
        message = await client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=1024,
            system=(
                "You are a world-class GRE tutor and psychometrician. "
                "Generate concise, evidence-based study plans using real data. "
                "Always follow the exact output format specified."
            ),
            messages=[{"role": "user", "content": prompt}],
        )
        plan: str = message.content[0].text
        logger.info("Study plan generated | session_id={sid} tokens={tokens}", sid=session.id, tokens=message.usage.output_tokens)
        return plan

    except anthropic.APIStatusError as e:
        logger.error("Anthropic API error | status={status}", status=e.status_code)
        return _fallback_plan(summary)
    except Exception as e:
        logger.exception("Unexpected error generating study plan | error={error}", error=str(e))
        return _fallback_plan(summary)


def _fallback_plan(summary: SessionSummary) -> str:
    weak = [(t, s) for t, s in summary.topic_breakdown.items() if s.accuracy < 0.6]
    primary = weak[0][0] if weak else list(summary.topic_breakdown.keys())[0] if summary.topic_breakdown else "Verbal Reasoning"
    secondary = weak[1][0] if len(weak) > 1 else "Data Analysis"

    return f"""STEP 1 — Master {primary} Fundamentals
Your accuracy in {primary} ({summary.topic_breakdown.get(primary, type('', (), {'accuracy': 0})()).accuracy*100:.0f}% if seen) \
indicates a gap in foundational concepts. Work through the {primary} chapter in the Manhattan Prep 5lb Book of GRE Practice Problems, \
solving 20 problems per session with full error analysis. For Vocabulary, use the Magoosh GRE Vocabulary Flashcard app (1,000 cards) \
with a 15-card daily review cycle.
📌 2-Week Goal: Score ≥75% on a 30-question {primary} practice set from ETS Official Guide.

STEP 2 — Targeted Drilling on {secondary}
Alternate days between {secondary} and revisiting {primary} to reinforce retention. \
For Data Analysis, work through Khan Academy's Statistics & Probability series and then apply it to GRE-format problems. \
After each incorrect answer, write a one-sentence explanation of the reasoning gap — this metacognitive step accelerates learning by ~40%.
📌 2-Week Goal: Complete 60 mixed-topic drills with ≥70% accuracy; reduce per-question time to under 90 seconds.

STEP 3 — Full-Length Adaptive Practice + Review Loop
Take one full-length GRE PowerPrep practice test (free from ETS). \
Segment your review by item difficulty: first fix all easy mistakes (difficulty < 0.4), then medium (0.4–0.7). \
Ignore hard items (> 0.7) until you've closed the foundation gaps.
📌 2-Week Goal: PowerPrep score improvement of ≥3 points above your current θ={summary.final_theta:.2f} baseline \
(targeting θ > {summary.final_theta + 0.4:.2f})."""
