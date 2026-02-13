"""
scoring.py
──────────
Scoring and ranking logic for candidate YouTube videos.

Each video is assigned a composite score (0–100) based on weighted
signals that map to the user's selection criteria.
"""

from __future__ import annotations

import math
from typing import Any


# ── Weight configuration ─────────────────────────────────────────────────
# Tune these weights to shift emphasis between criteria.
WEIGHTS = {
    "subscriber_score":  0.20,   # Channel credibility
    "view_score":        0.30,   # Popularity / reach
    "like_ratio_score":  0.25,   # Audience approval (proxy for "not too many negatives")
    "recency_score":     0.15,   # Freshness
    "duration_score":    0.10,   # Ideal length preference
}


def _log_normalize(value: float, median: float = 10_000) -> float:
    """
    Squash a raw count into [0, 1] using log scaling.
    `median` controls the inflection point.
    """
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(median * 100))


def _compute_subscriber_score(subscriber_count: int) -> float:
    """Higher subscriber count → higher score (log-scaled)."""
    return _log_normalize(subscriber_count, median=100_000)


def _compute_view_score(view_count: int, group_max_views: int) -> float:
    """Views relative to the best video in this search group."""
    if group_max_views == 0:
        return 0.0
    return view_count / group_max_views


def _compute_like_ratio_score(like_count: int, view_count: int) -> float:
    """
    Like-to-view ratio as a proxy for positive reception.
    YouTube removed public dislike counts, so we use like/view ratio.
    A ratio ≥ 4% is excellent; ≥ 2% is good.
    """
    if view_count == 0:
        return 0.0
    ratio = like_count / view_count
    # Scale: 4% → 1.0, 0% → 0.0
    return min(1.0, ratio / 0.04)


def _compute_recency_score(days_since_published: int) -> float:
    """More recent videos score higher.  Max age is ~540 days (18 months)."""
    max_days = 18 * 30
    if days_since_published >= max_days:
        return 0.0
    return 1.0 - (days_since_published / max_days)


def _compute_duration_score(duration_seconds: int) -> float:
    """
    Prefer videos in the 8-18 minute sweet spot.
    Acceptable range: 5-25 minutes (enforced by hard filter).
    """
    ideal_min = 8 * 60
    ideal_max = 18 * 60
    if ideal_min <= duration_seconds <= ideal_max:
        return 1.0
    # Linearly decay outside the ideal range
    if duration_seconds < ideal_min:
        return max(0.0, duration_seconds / ideal_min)
    # duration_seconds > ideal_max
    return max(0.0, 1.0 - (duration_seconds - ideal_max) / (25 * 60 - ideal_max))


def score_videos(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Score and rank a list of enriched video dicts.

    Each video dict gets additional keys:
        "scores"        → dict of individual sub-scores
        "total_score"   → weighted composite (0–100)

    Returns the list sorted by total_score descending.
    """
    if not videos:
        return []

    # Group-level stats for relative scoring
    max_views = max(v.get("view_count", 0) for v in videos) or 1

    scored = []
    for v in videos:
        sub = {
            "subscriber_score": _compute_subscriber_score(v.get("subscriber_count", 0)),
            "view_score":       _compute_view_score(v.get("view_count", 0), max_views),
            "like_ratio_score": _compute_like_ratio_score(
                v.get("like_count", 0), v.get("view_count", 0)
            ),
            "recency_score":    _compute_recency_score(v.get("days_since_published", 999)),
            "duration_score":   _compute_duration_score(v.get("duration_seconds", 0)),
        }

        total = sum(sub[k] * WEIGHTS[k] for k in WEIGHTS) * 100

        scored.append({
            **v,
            "scores":      sub,
            "total_score": round(total, 2),
        })

    scored.sort(key=lambda x: x["total_score"], reverse=True)
    return scored


def format_ranking_table(scored_videos: list[dict[str, Any]], top_n: int = 10) -> str:
    """
    Return a human-readable ranking table for the agent to reason over.
    """
    lines = [
        f"{'Rank':<5} {'Score':<8} {'Views':>12} {'Subs':>12} "
        f"{'Likes':>10} {'Mins':>6}  Title",
        "─" * 110,
    ]
    for i, v in enumerate(scored_videos[:top_n], 1):
        mins = v["duration_seconds"] / 60
        lines.append(
            f"{i:<5} {v['total_score']:<8.1f} {v['view_count']:>12,} "
            f"{v['subscriber_count']:>12,} {v['like_count']:>10,} "
            f"{mins:>6.1f}  {v['title'][:60]}"
        )
    return "\n".join(lines)
