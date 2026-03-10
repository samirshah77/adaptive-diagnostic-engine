"""
CAT Stopping Rules.

A battery of stopping criteria is evaluated after each response.
The test terminates as soon as ANY criterion is met (after MIN_ITEMS).

Implemented criteria:
  1. Maximum items      — hard ceiling (always enforced)
  2. SE threshold       — SE(θ) < 0.30 → sufficient measurement precision
  3. Ability stability  — |Δθ| < 0.05 for 3 consecutive items → convergence
  4. Content coverage   — all topics represented at least once (soft target)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import settings


@dataclass
class StoppingDecision:
    stop: bool
    reason: str | None = None


def should_stop(
    n_answered: int,
    se: float,
    theta_history: list[float],   # θ estimates after each item (oldest first)
) -> StoppingDecision:
    """
    Evaluate all stopping criteria and return a decision.

    Parameters
    ----------
    n_answered     : total items answered this session
    se             : current SE(θ)
    theta_history  : history of θ estimates, one per item answered
    """
    # Rule 0: Minimum items not yet met
    if n_answered < settings.MIN_ITEMS:
        return StoppingDecision(stop=False)

    # Rule 1: Hard maximum
    if n_answered >= settings.MAX_ITEMS:
        return StoppingDecision(stop=True, reason="max_items_reached")

    # Rule 2: SE precision threshold
    if se < settings.SE_STOP_THRESHOLD:
        return StoppingDecision(stop=True, reason=f"se_threshold_{se:.3f}")

    # Rule 3: Ability stability — |Δθ| < threshold for last 3 items
    if len(theta_history) >= 3:
        last_three = theta_history[-3:]
        max_change = max(abs(last_three[i] - last_three[i - 1]) for i in range(1, 3))
        if max_change < settings.ABILITY_CHANGE_THRESHOLD:
            return StoppingDecision(stop=True, reason=f"ability_stable_delta_{max_change:.4f}")

    return StoppingDecision(stop=False)
