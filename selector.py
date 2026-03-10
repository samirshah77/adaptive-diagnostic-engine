"""
Computerised Adaptive Testing — Item Selection Module.

══════════════════════════════════════════════════════════════════════════════
  Item Selection Strategy: Maximum Fisher Information (MFI) with
  Content Balancing and Exposure Control
══════════════════════════════════════════════════════════════════════════════

  Pure MFI selects the item maximising I(θ̂) from the unused item pool:

    i* = argmax_{i ∉ S} I_i(θ̂)

  This maximises measurement precision at the current ability estimate but
  can lead to:
    • Over-representation of items near b=0 (high information at average θ)
    • Ignoring content blueprint requirements
    • Item over-exposure security risks

  We address all three with:

  1. Content-Constrained MFI (CC-MFI)
     ─────────────────────────────────
     At each step, determine which topic is most "behind" its target proportion.
     If a topic deficit exceeds a threshold (0.15), restrict the item pool to
     that topic. Otherwise, run unrestricted MFI.

     Deficit_k = target_k − actual_k    for each topic k

  2. Sympson-Hetter Exposure Control
     ─────────────────────────────────
     Item i is included in the candidate pool only if:
       U(0,1) < K_i = min(r_target / r_i, 1.0)
     where r_target = ITEM_EXPOSURE_MAX_RATE and r_i = usage_rate of item i.

     This ensures no item is used in more than ~40% of test administrations.

══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from loguru import logger

from app.core.config import settings
from app.services.irt.models import ItemParams, item_information, b_to_difficulty


@dataclass
class CandidateItem:
    """An item under consideration for selection."""
    id: str
    params: ItemParams
    topic: str
    difficulty: float
    tags: list[str]
    exposure_count: int
    total_administrations: int     # across all sessions that passed this item


def select_next_item(
    theta: float,
    candidates: list[CandidateItem],
    answered_ids: set[str],
    topic_counts: dict[str, int],     # current session: topic → items answered
    total_answered: int,
) -> CandidateItem | None:
    """
    Select the optimal next item using CC-MFI with exposure control.

    Parameters
    ----------
    theta           : current ability estimate
    candidates      : full item pool (all unadministered items in DB)
    answered_ids    : question IDs already answered in this session
    topic_counts    : {topic: count_in_session}
    total_answered  : total items answered so far in this session

    Returns
    -------
    The best CandidateItem, or None if no suitable item exists.
    """
    # Remove already-answered items
    pool = [c for c in candidates if c.id not in answered_ids]
    if not pool:
        return None

    # ── Step 1: Exposure control (Sympson-Hetter) ─────────────────────────
    # Compute a pseudo-usage-rate from cumulative exposure_count
    # (In a real deployment, this would be the rate over the last N sessions)
    exposure_filtered = []
    for item in pool:
        if item.total_administrations == 0:
            exposure_rate = 0.0
        else:
            exposure_rate = item.exposure_count / max(item.total_administrations, 1)

        if exposure_rate < settings.ITEM_EXPOSURE_MAX_RATE:
            exposure_filtered.append(item)
        else:
            # Probabilistic override: include anyway with probability K_i
            k = min(settings.ITEM_EXPOSURE_MAX_RATE / max(exposure_rate, 1e-6), 1.0)
            if random.random() < k:
                exposure_filtered.append(item)

    pool = exposure_filtered if exposure_filtered else pool  # fallback if all overexposed

    # ── Step 2: Content balancing ──────────────────────────────────────────
    target_weights = settings.CONTENT_WEIGHTS
    restricted_pool: list[CandidateItem] | None = None

    if total_answered >= 1:
        # Compute observed proportions vs targets
        deficits = {}
        for topic, target in target_weights.items():
            actual = topic_counts.get(topic, 0) / total_answered
            deficits[topic] = target - actual

        # If the most deficit topic has fallen behind by > 15 percentage points,
        # restrict to items from that topic
        most_deficit_topic = max(deficits, key=deficits.get)
        if deficits[most_deficit_topic] > 0.15:
            topic_pool = [c for c in pool if c.topic == most_deficit_topic]
            if topic_pool:
                restricted_pool = topic_pool
                logger.debug(
                    "Content balancing: restricting to topic={topic} deficit={deficit:.2f}",
                    topic=most_deficit_topic,
                    deficit=deficits[most_deficit_topic],
                )

    active_pool = restricted_pool if restricted_pool is not None else pool

    # ── Step 3: Maximum Fisher Information ────────────────────────────────
    best_item = max(active_pool, key=lambda c: item_information(theta, c.params))

    logger.debug(
        "MFI selected item={id} topic={topic} b={b:.3f} info={info:.4f}",
        id=best_item.id,
        topic=best_item.topic,
        b=best_item.params.b,
        info=item_information(theta, best_item.params),
    )
    return best_item


def compute_topic_deficit(
    topic_counts: dict[str, int],
    total_answered: int,
) -> dict[str, float]:
    """Return per-topic coverage deficit (target − actual proportion)."""
    if total_answered == 0:
        return {t: w for t, w in settings.CONTENT_WEIGHTS.items()}
    return {
        topic: settings.CONTENT_WEIGHTS.get(topic, 0.0) - (topic_counts.get(topic, 0) / total_answered)
        for topic in settings.CONTENT_WEIGHTS
    }
