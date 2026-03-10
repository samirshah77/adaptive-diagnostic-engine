"""
Ability Estimators for Computerised Adaptive Testing.

══════════════════════════════════════════════════════════════════════════════
  Two estimators are provided:

  1. EAP (Expected A Posteriori) — Bayesian estimator using Gaussian quadrature
  ─────────────────────────────────────────────────────────────────────────────
  The EAP estimator integrates over the posterior distribution:

    π(θ | u) ∝ L(u | θ) · g(θ)

  Where:
    L(u | θ) = Π_i P_i(θ)^u_i · [1 − P_i(θ)]^(1−u_i)   (likelihood)
    g(θ)     = N(μ_0, σ_0²)                               (prior)

  The posterior mean (EAP estimate) is computed via Gauss-Hermite quadrature:

    θ̂_EAP = ∫ θ · π(θ|u) dθ / ∫ π(θ|u) dθ

  Posterior variance:
    Var(θ|u) = ∫ θ² · π(θ|u) dθ / ∫ π(θ|u) dθ  −  θ̂²_EAP
    SE_EAP   = √Var(θ|u)

  EAP is preferred over MLE for small n (< 5 items) because:
    • Always defined (no convergence issues)
    • Incorporates prior — pulls extreme estimates toward the mean
    • Shrinkage prevents implausible estimates from all-correct/all-wrong starts

  2. MLE (Maximum Likelihood Estimation) — via Newton-Raphson
  ─────────────────────────────────────────────────────────────────────────────
  Maximises the log-likelihood L(θ | u) using the score equation:

    θ_{t+1} = θ_t − ∂ℓ/∂θ / ∂²ℓ/∂θ²

  First derivative:  ∂ℓ/∂θ = Σ_i a_i D (u_i − P_i) (P_i − c_i) / (P_i(1−c_i))
  Second derivative: ∂²ℓ/∂θ² = −I_test(θ)   (negative Fisher information)

  MLE is used as a refinement step once ≥ 5 items are answered and the EAP
  estimate has converged away from the boundaries.

══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass

from app.core.config import settings
from app.services.irt.models import ItemParams, p_correct, D, item_information


@dataclass(frozen=True, slots=True)
class AbilityEstimate:
    """Result of an ability estimation step."""
    theta: float      # Point estimate
    se: float         # Standard error
    method: str       # "EAP" | "MLE"
    info: float       # Total test information at estimate


# ── Quadrature grid (built once at import time) ──────────────────────────────

_THETA_GRID: np.ndarray = np.linspace(
    settings.EAP_THETA_MIN,
    settings.EAP_THETA_MAX,
    settings.EAP_QUADRATURE_POINTS,
)

# Gaussian prior weights: g(θ) = N(μ₀, σ₀²)
_PRIOR_WEIGHTS: np.ndarray = np.exp(
    -0.5 * (((_THETA_GRID - settings.EAP_PRIOR_MEAN) / settings.EAP_PRIOR_SD) ** 2)
)
_PRIOR_WEIGHTS /= _PRIOR_WEIGHTS.sum()   # Normalise to sum = 1


# ── EAP Estimator ─────────────────────────────────────────────────────────────

def estimate_eap(
    responses: list[tuple[ItemParams, bool]],
) -> AbilityEstimate:
    """
    EAP ability estimate using Gaussian quadrature.

    Parameters
    ----------
    responses : list of (ItemParams, is_correct) tuples

    Returns
    -------
    AbilityEstimate with theta, se, and total test information
    """
    # Start with log-prior weights for numerical stability
    log_posterior = np.log(_PRIOR_WEIGHTS + 1e-300)

    for item, correct in responses:
        for k, theta in enumerate(_THETA_GRID):
            p = p_correct(float(theta), item)
            # Log-likelihood contribution for this item
            ll = math.log(p + 1e-300) if correct else math.log(1.0 - p + 1e-300)
            log_posterior[k] += ll

    # Numerically stable normalisation via log-sum-exp
    log_posterior -= log_posterior.max()
    posterior = np.exp(log_posterior)
    posterior /= posterior.sum()

    theta_hat = float(np.dot(_THETA_GRID, posterior))
    variance = float(np.dot(_THETA_GRID ** 2, posterior)) - theta_hat ** 2
    se = math.sqrt(max(variance, 1e-9))

    # Total information at the EAP estimate
    items = [item for item, _ in responses]
    info = sum(item_information(theta_hat, it) for it in items)

    return AbilityEstimate(theta=round(theta_hat, 6), se=round(se, 6), method="EAP", info=round(info, 6))


# ── MLE Estimator (Newton-Raphson) ────────────────────────────────────────────

def estimate_mle(
    responses: list[tuple[ItemParams, bool]],
    initial_theta: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-5,
) -> AbilityEstimate:
    """
    MLE ability estimate via Newton-Raphson optimisation.

    Falls back to boundary estimate (±3.5) when all responses are
    correct/incorrect (undefined MLE) — matches standard CAT practice.

    Parameters
    ----------
    responses      : list of (ItemParams, is_correct) tuples
    initial_theta  : starting point for iteration
    max_iter       : maximum Newton-Raphson iterations
    tol            : convergence tolerance on |Δθ|

    Returns
    -------
    AbilityEstimate with theta, se, and total test information
    """
    if not responses:
        return AbilityEstimate(theta=0.0, se=99.0, method="MLE", info=0.0)

    # Check for all-correct / all-incorrect (boundary cases)
    if all(c for _, c in responses):
        theta_hat = min(3.5, initial_theta + 1.0)
    elif not any(c for _, c in responses):
        theta_hat = max(-3.5, initial_theta - 1.0)
    else:
        theta_hat = initial_theta
        for iteration in range(max_iter):
            score = 0.0      # ∂ℓ/∂θ
            neg_info = 0.0   # −∂²ℓ/∂θ²

            for item, correct in responses:
                p = p_correct(theta_hat, item)
                q = 1.0 - p
                # 3PL score equation
                factor = D * item.a * (p - item.c) / (p * (1.0 - item.c) + 1e-12)
                u = 1.0 if correct else 0.0
                score += factor * (u - p)
                neg_info += item_information(theta_hat, item)

            if neg_info < 1e-9:
                break

            step = score / (neg_info + 1e-9)
            theta_hat += step
            theta_hat = max(-4.5, min(4.5, theta_hat))

            if abs(step) < tol:
                break

    items = [item for item, _ in responses]
    info = sum(item_information(theta_hat, it) for it in items)
    se = 1.0 / math.sqrt(max(info, 1e-9))

    return AbilityEstimate(theta=round(theta_hat, 6), se=round(se, 6), method="MLE", info=round(info, 6))


# ── Adaptive dispatcher ────────────────────────────────────────────────────────

def update_ability(
    responses: list[tuple[ItemParams, bool]],
    current_estimate: AbilityEstimate | None = None,
) -> AbilityEstimate:
    """
    Choose the best estimator given current response count.

    • n < 5 or all same: EAP (stable, handles boundary cases)
    • n >= 5           : MLE initialised at EAP estimate (efficient, asymptotically unbiased)
    """
    n = len(responses)

    # Always compute EAP as baseline
    eap = estimate_eap(responses)

    if n < 5:
        return eap

    # For larger samples, refine with MLE starting from EAP estimate
    all_same = all(c for _, c in responses) or not any(c for _, c in responses)
    if all_same:
        return eap

    return estimate_mle(responses, initial_theta=eap.theta)
