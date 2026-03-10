"""
IRT Model Functions — supports 1PL (Rasch) and 3PL models.

══════════════════════════════════════════════════════════════════════════════
  3-Parameter Logistic (3PL) Model
══════════════════════════════════════════════════════════════════════════════

  P(θ | a, b, c) = c + (1 - c) · σ(Da(θ - b))

  Where:
    θ  — student ability (latent trait, logit scale ≈ −4 to +4)
    a  — discrimination: how steeply P rises around b (typically 0.5–2.5)
    b  — difficulty: ability level at which P = (c + 1) / 2 (logit scale)
    c  — pseudo-guessing: lower asymptote (typically 0.0–0.35)
    D  — scaling constant = 1.702 (maps logistic to normal-ogive scale)

  Fisher Information for a single item:
    I(θ | a, b, c) = a²D² · [P(θ) − c]² · [1 − P(θ)] / [P(θ) · (1 − c)²]

  Test Information:
    I_test(θ) = Σ_i I_i(θ)   (sum over all administered items)

  Standard Error of Measurement:
    SE(θ) = 1 / √I_test(θ)

══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# D = 1.702 — the standard scaling constant used in educational testing
D: float = 1.702


@dataclass(frozen=True, slots=True)
class ItemParams:
    """IRT item parameters — immutable value object."""
    a: float  # discrimination   (default 1.0 for 1PL)
    b: float  # difficulty        (logit scale)
    c: float  # pseudo-guessing   (0.0 for 1PL / 2PL)

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise ValueError(f"Discrimination 'a' must be > 0, got {self.a}")
        if not 0.0 <= self.c < 1.0:
            raise ValueError(f"Guessing 'c' must be in [0, 1), got {self.c}")


# ── Core probability function ────────────────────────────────────────────────

def p_correct(theta: float, item: ItemParams) -> float:
    """
    3PL probability of a correct response.
    Numerically stable via log-sum-exp for extreme θ values.
    """
    z = D * item.a * (theta - item.b)
    # Clamp to avoid overflow in exp
    z = max(-500.0, min(500.0, z))
    logistic = 1.0 / (1.0 + math.exp(-z))
    return item.c + (1.0 - item.c) * logistic


# ── Fisher Information ───────────────────────────────────────────────────────

def item_information(theta: float, item: ItemParams) -> float:
    """
    Fisher Information of a single item at ability θ.

    This quantifies how much information an item contributes to θ estimation.
    MFI selects the item maximising this value at current θ estimate.
    """
    p = p_correct(theta, item)
    q = 1.0 - p
    if p <= 0.0 or q <= 0.0:
        return 0.0
    numerator = (D * item.a) ** 2 * (p - item.c) ** 2 * q
    denominator = p * (1.0 - item.c) ** 2
    if denominator < 1e-12:
        return 0.0
    return numerator / denominator


def test_information(theta: float, items: list[ItemParams]) -> float:
    """Total Fisher Information at θ for a set of administered items."""
    return sum(item_information(theta, item) for item in items)


def standard_error(theta: float, items: list[ItemParams]) -> float:
    """
    Standard Error of Measurement = 1 / √I_test(θ).
    Returns ∞ (encoded as 99.0) when no items have been administered.
    """
    info = test_information(theta, items)
    if info < 1e-9:
        return 99.0
    return 1.0 / math.sqrt(info)


# ── Conversion helpers ───────────────────────────────────────────────────────

def difficulty_to_b(difficulty: float) -> float:
    """
    Normalised difficulty [0.1, 1.0] → IRT b parameter (logit scale).
    Maps through a scaled logit: difficulty 0.5 → b ≈ 0.0
    """
    # Re-scale to (0.05, 0.95) to keep logit finite
    p = 0.05 + 0.90 * max(0.1, min(1.0, difficulty))
    return math.log(p / (1.0 - p))


def b_to_difficulty(b: float) -> float:
    """IRT b → normalised difficulty [0.1, 1.0]."""
    p = 1.0 / (1.0 + math.exp(-b))
    return (p - 0.05) / 0.90
