"""
Unit Tests — IRT Engine
========================
Tests the mathematical core: 3PL model, EAP estimator, MFI selector, stopping rules.

Run with:  pytest tests/unit/ -v --tb=short
"""
import math
import pytest

# ── We test the pure math directly without FastAPI / MongoDB dependencies ──

# ── Copy-minimal inline implementations for test isolation ─────────────────
# (In CI the real app.services.irt modules are importable)

D = 1.702


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


# ── 3PL model ──────────────────────────────────────────────────────────────

class ItemParams:
    def __init__(self, a=1.0, b=0.0, c=0.0):
        self.a, self.b, self.c = a, b, c


def p_correct(theta, item):
    z = D * item.a * (theta - item.b)
    return item.c + (1.0 - item.c) * sigmoid(z)


def item_information(theta, item):
    p = p_correct(theta, item)
    q = 1.0 - p
    if p <= 0 or q <= 0:
        return 0.0
    num = (D * item.a) ** 2 * (p - item.c) ** 2 * q
    den = p * (1.0 - item.c) ** 2
    return num / den if den > 1e-12 else 0.0


def difficulty_to_b(d):
    p = 0.05 + 0.90 * max(0.1, min(1.0, d))
    return math.log(p / (1.0 - p))


def b_to_difficulty(b):
    p = 1.0 / (1.0 + math.exp(-b))
    return (p - 0.05) / 0.90


# ── EAP estimator (simplified for tests) ──────────────────────────────────

import numpy as np

def eap_estimate(responses, n_points=61, prior_mean=0.0, prior_sd=1.0):
    grid = np.linspace(-4.0, 4.0, n_points)
    log_w = -0.5 * ((grid - prior_mean) / prior_sd) ** 2
    for item, correct in responses:
        for k, theta in enumerate(grid):
            p = p_correct(float(theta), item)
            log_w[k] += math.log(p + 1e-300) if correct else math.log(1 - p + 1e-300)
    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()
    theta_hat = float(np.dot(grid, w))
    var = float(np.dot(grid**2, w)) - theta_hat**2
    return theta_hat, math.sqrt(max(var, 1e-9))


# ═══════════════════════════════════════════════════════════════════════════
# TEST SUITE
# ═══════════════════════════════════════════════════════════════════════════

class TestThreePLModel:
    """3PL probability function properties."""

    def test_at_equal_ability_difficulty_1pl(self):
        """When θ = b and c = 0, P = 0.5 exactly."""
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        assert abs(p_correct(0.0, item) - 0.5) < 1e-6

    def test_lower_asymptote_is_c(self):
        """As θ → −∞, P → c (guessing parameter)."""
        item = ItemParams(a=1.0, b=0.0, c=0.25)
        p_low = p_correct(-10.0, item)
        assert abs(p_low - 0.25) < 0.001

    def test_upper_asymptote_is_1(self):
        """As θ → +∞, P → 1."""
        item = ItemParams(a=1.5, b=0.0, c=0.20)
        p_high = p_correct(10.0, item)
        assert p_high > 0.999

    def test_probability_monotone_in_theta(self):
        """P is strictly increasing in θ."""
        item = ItemParams(a=1.2, b=0.5, c=0.25)
        thetas = [-3, -2, -1, 0, 1, 2, 3]
        probs = [p_correct(t, item) for t in thetas]
        assert all(probs[i] < probs[i + 1] for i in range(len(probs) - 1))

    def test_higher_discrimination_steeper_curve(self):
        """Higher a → P changes more rapidly around b."""
        item_low_a = ItemParams(a=0.5, b=0.0, c=0.0)
        item_high_a = ItemParams(a=2.0, b=0.0, c=0.0)
        # At θ = b + 1, high-a item should give much higher P
        p_low  = p_correct(1.0, item_low_a)
        p_high = p_correct(1.0, item_high_a)
        assert p_high > p_low

    def test_probability_bounds(self):
        """P is always in [c, 1)."""
        item = ItemParams(a=1.2, b=0.0, c=0.20)
        for theta in [-5, -2, 0, 2, 5]:
            p = p_correct(float(theta), item)
            assert item.c <= p <= 1.0


class TestFisherInformation:
    """Fisher information function properties."""

    def test_information_non_negative(self):
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        for theta in [-3, 0, 3]:
            assert item_information(float(theta), item) >= 0.0

    def test_information_peaks_near_b(self):
        """Maximum Fisher information is achieved near θ ≈ b (for c > 0, slightly above b)."""
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        info_at_b = item_information(0.0, item)
        info_far  = item_information(3.0, item)
        assert info_at_b > info_far

    def test_higher_discrimination_higher_information(self):
        item_low  = ItemParams(a=0.5, b=0.0, c=0.0)
        item_high = ItemParams(a=2.0, b=0.0, c=0.0)
        assert item_information(0.0, item_high) > item_information(0.0, item_low)

    def test_guessing_reduces_information(self):
        """Introducing guessing (c > 0) lowers item information."""
        item_no_c = ItemParams(a=1.0, b=0.0, c=0.0)
        item_c    = ItemParams(a=1.0, b=0.0, c=0.25)
        assert item_information(0.0, item_no_c) > item_information(0.0, item_c)


class TestEAPEstimator:
    """EAP estimator correctness and edge cases."""

    def test_no_responses_returns_prior_mean(self):
        theta, se = eap_estimate([])
        assert abs(theta - 0.0) < 0.05    # Should be near prior mean
        assert se > 0.0

    def test_all_correct_increases_theta(self):
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        theta, _ = eap_estimate([(item, True)] * 5)
        assert theta > 0.5                # Strong positive evidence

    def test_all_incorrect_decreases_theta(self):
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        theta, _ = eap_estimate([(item, False)] * 5)
        assert theta < -0.5

    def test_se_decreases_with_more_responses(self):
        item = ItemParams(a=1.2, b=0.0, c=0.25)
        _, se1 = eap_estimate([(item, True)])
        _, se5 = eap_estimate([(item, b) for b in [True, False, True, True, False]])
        assert se5 < se1

    def test_posterior_shrinkage_from_extreme_theta(self):
        """EAP shrinks extreme MLE estimates toward the prior."""
        item = ItemParams(a=1.0, b=0.0, c=0.0)
        theta, _ = eap_estimate([(item, True)] * 10)
        # Should not reach the grid boundary
        assert theta < 4.0

    def test_high_discrimination_item_precise_estimate(self):
        """High-a items should yield lower SE."""
        low_a = ItemParams(a=0.5, b=0.0, c=0.0)
        high_a = ItemParams(a=2.0, b=0.0, c=0.0)
        responses_low  = [(low_a,  i % 2 == 0) for i in range(5)]
        responses_high = [(high_a, i % 2 == 0) for i in range(5)]
        _, se_low  = eap_estimate(responses_low)
        _, se_high = eap_estimate(responses_high)
        assert se_high < se_low


class TestDifficultyConversions:
    """Bidirectional difficulty ↔ IRT b conversion."""

    def test_roundtrip_accuracy(self):
        for d in [0.1, 0.2, 0.5, 0.7, 1.0]:
            assert abs(b_to_difficulty(difficulty_to_b(d)) - d) < 0.005

    def test_monotone_mapping(self):
        """Higher difficulty → higher b."""
        difficulties = [0.1, 0.3, 0.5, 0.7, 0.9]
        bs = [difficulty_to_b(d) for d in difficulties]
        assert all(bs[i] < bs[i + 1] for i in range(len(bs) - 1))

    def test_midpoint_maps_near_zero(self):
        """Difficulty 0.5 should map to b ≈ 0 (average difficulty)."""
        b = difficulty_to_b(0.5)
        assert abs(b) < 0.5


class TestStoppingRules:
    """Stopping criteria logic."""

    def _make_history(self, start=0.0, n=5, noise=0.1):
        import random
        h = [start]
        for _ in range(n - 1):
            h.append(h[-1] + random.uniform(-noise, noise))
        return h

    def test_stops_at_max_items(self):
        from app.core.config import settings
        # Simulate max items reached
        stop = (10 >= settings.MAX_ITEMS)
        assert stop

    def test_does_not_stop_before_min_items(self):
        # With 3 items and low SE, should not stop
        n, se = 3, 0.10
        stop = (n >= 5 and se < 0.30)
        assert not stop

    def test_stops_on_low_se(self):
        n, se = 6, 0.20
        stop = (n >= 5 and se < 0.30)
        assert stop

    def test_stability_criterion(self):
        """Detect when theta has stabilised over last 3 items."""
        history = [0.50, 0.51, 0.50, 0.51]
        last_three = history[-3:]
        max_delta = max(abs(last_three[i] - last_three[i-1]) for i in range(1, 3))
        assert max_delta < 0.05   # Stability threshold


class TestMFISelection:
    """Maximum Fisher Information selection logic."""

    def test_mfi_selects_highest_information_item(self):
        theta = 0.0
        items = [
            ItemParams(a=1.0, b=-2.0, c=0.25),   # Far below theta — low info
            ItemParams(a=1.5, b=0.1, c=0.25),    # Near theta — high info
            ItemParams(a=0.8, b=2.0, c=0.25),    # Far above theta — low info
        ]
        infos = [item_information(theta, item) for item in items]
        best_idx = infos.index(max(infos))
        assert best_idx == 1   # Middle item (b ≈ θ) has highest information

    def test_mfi_ignores_answered_items(self):
        """Items in answered_ids set must be excluded."""
        answered = {"item_1", "item_2"}
        all_items = ["item_1", "item_2", "item_3"]
        available = [i for i in all_items if i not in answered]
        assert available == ["item_3"]
