"""Cold-only evaluation: rank the cold candidates for the cold cohort, labels = new films watched."""

from __future__ import annotations

import numpy as np

from common import metrics, per_user_ndcg, topk


def evaluate(ctx, scores: np.ndarray, rows: np.ndarray, k: int = 10, return_per_user: bool = False):
    ph = ctx.phase
    tie = ctx.year[ctx.cand]  # deterministic tie-break: newer first, then id
    rec = topk(scores, ctx.cand_ids, k, tie=tie)
    labels = [ph.labels_new[r] & set(ctx.cand_ids.tolist()) for r in rows]
    m = metrics(rec, labels, n_catalog=len(ctx.cand_ids))
    if return_per_user:
        return m, per_user_ndcg(rec, labels), rec
    return m


def short(m: dict) -> str:
    return (f"NDCG {m['ndcg_at_10']:.4f} | Recall {m['recall_at_10_min_k']:.4f} | Hit {m['hitrate_at_10']:.4f}"
            f" | Cov {m.get('coverage_at_10', float('nan')):.3f} | users {m['users']}")
