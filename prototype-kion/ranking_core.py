"""Deterministic top-k ranking over a caller-supplied catalog of Kion item IDs."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def method_for_history(interaction_count: int) -> str:
    """Select the ranking method from the number of distinct watched films."""
    if interaction_count < 0:
        raise ValueError("interaction_count must be nonnegative")
    if interaction_count == 0:
        return "popularity"
    if interaction_count <= 2:
        return "genre_watched_pct"
    return "itemknn"


def rank_items(
    item_ids: np.ndarray,
    scores: np.ndarray,
    *,
    exclude: Iterable[int] = (),
    limit: int = 10,
    tie_break: np.ndarray | None = None,
) -> np.ndarray:
    """Return IDs by descending score, descending tie_break, then ascending ID.

    Pass only eligible catalog items, with one aligned score per unique ID.
    Excluded IDs and non-finite scores are ineligible. Inputs are not mutated.
    """
    item_ids, scores = np.asarray(item_ids, dtype=np.int64), np.asarray(scores)
    if item_ids.ndim != 1 or item_ids.shape != scores.shape:
        raise ValueError("item_ids and scores must be aligned one-dimensional arrays")
    if tie_break is not None:
        tie_break = np.asarray(tie_break)
        if item_ids.shape != tie_break.shape:
            raise ValueError("tie_break must align with item_ids")

    eligible = np.isfinite(scores)
    excluded_ids = tuple(exclude)
    if excluded_ids:
        eligible &= ~np.isin(item_ids, excluded_ids)
    rows = np.flatnonzero(eligible)
    if limit <= 0 or rows.size == 0:
        return item_ids[:0]
    if rows.size > limit:
        eligible_scores = scores[rows]
        cutoff = np.partition(eligible_scores, -limit)[-limit]
        rows = rows[eligible_scores >= cutoff]
    if tie_break is None:
        order = np.lexsort((-item_ids[rows], scores[rows]))[::-1]
    else:
        order = np.lexsort((-item_ids[rows], tie_break[rows], scores[rows]))[::-1]
    return item_ids[rows[order[:limit]]]
