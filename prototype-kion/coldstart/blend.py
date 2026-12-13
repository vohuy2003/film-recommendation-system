"""Put cold films into the ensemble's top 10 through reserved slots with a threshold.

final top 10 = ensemble top 10 (warm films), then for k slots at fixed positions the best cold films of
the user replace the ensemble item at that position IF the cold film's gate score >= theta (a global
percentile of the gate over the cohort).  k = 0 is the ensemble unchanged.

Evaluation on the EXTENDED catalog (protocol catalog + cold candidates), labels = protocol labels
(warm films) + new films; also NDCG on warm labels only (damage check) and on new labels only.
"""

from __future__ import annotations

import json

import numpy as np

from common import DISCOUNTS, K, metrics, paired_bootstrap, per_user_ndcg

POSITIONS = {"end": [10, 9], "mid": [5, 10], "front": [3, 7]}   # 1-based; first entry used when k = 1


def load_top(path, user_ids: np.ndarray) -> np.ndarray:
    with np.load(path) as z:
        ids, users = z["top100_ids"], z["user_ids"]
    pos = np.searchsorted(users, user_ids)
    if not np.array_equal(users[pos], user_ids):
        raise ValueError(f"{path}: cohort differs")
    return ids[pos]


def insert(base10: np.ndarray, cold_ranked: np.ndarray, cold_gate: np.ndarray, k: int, where: str,
           theta: float) -> np.ndarray:
    """base10: users x 10 warm ids; cold_ranked: users x >=k cold ids (best first); cold_gate same shape."""
    out = base10.copy()
    if k == 0:
        return out
    positions = POSITIONS[where][:k]
    for slot, pos in enumerate(sorted(positions)):
        ok = cold_gate[:, slot] >= theta
        # shift: replace the item at pos with the cold film, push the rest down, drop the last
        p = pos - 1
        shifted = np.concatenate([out[:, :p], cold_ranked[:, slot:slot + 1], out[:, p:K - 1]], axis=1)
        out = np.where(ok[:, None], shifted, out)
    return out


def evaluate_extended(rec: np.ndarray, labels_warm: list, labels_new: list, n_catalog: int) -> dict:
    full = [a | b for a, b in zip(labels_warm, labels_new)]
    res = {"all": metrics(rec, full, n_catalog), "warm_only": metrics(rec, labels_warm, n_catalog),
           "new_only": metrics(rec, labels_new, n_catalog)}
    res["share_lists_with_cold"] = None
    return res


def summary_line(res: dict) -> str:
    return (f"all {res['all']['ndcg_at_10']:.5f} | warm {res['warm_only']['ndcg_at_10']:.5f} | "
            f"new {res['new_only']['ndcg_at_10']:.4f} ({res['new_only']['users']} users) | cov {res['all']['coverage_at_10']:.4f}")
