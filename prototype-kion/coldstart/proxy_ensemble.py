"""Stand-in for the 4-member ensemble (Mult-VAE, EASE, eSASRec, hot-7-days) while their protocol
exports are not ready: EASE (lambda = 2000, the earlier selected value) + 0.3 * hot-7-days, both
z-scored per user.  It is ONLY used to develop and check the cold-film blending code; the final
blend reads the real `*_top100.npz` files of the other members (see blend.py --members).

Output: results/coldstart/proxy/{val,test}_full_top100.npz with user_ids, top100_ids, top100_scores,
meta (same layout as the eSASRec export).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import scipy.sparse as sp

from common import OUT, build_phase, log

LAMBDA = 2000.0
HOT_WEIGHT = 0.3
L = 100


def run(name: str) -> None:
    out = OUT / "proxy" / f"{name}_full_top100.npz"
    if out.exists():
        log(f"{out.name} exists")
        return
    ph = build_phase(name, verbose=False)
    warm = np.flatnonzero(ph.warm)
    col = -np.ones(len(ph.film_ids), np.int64)
    col[warm] = np.arange(len(warm))
    hist = ph.history
    users_all = np.unique(hist.user_id.to_numpy())
    r = np.searchsorted(users_all, hist.user_id.to_numpy())
    c = col[np.searchsorted(ph.film_ids, hist.item_id.to_numpy())]
    X = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(users_all), len(warm)))
    log(f"{name}: EASE on {X.shape} nnz {X.nnz}")
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += LAMBDA
    P = np.linalg.inv(G)
    B = (P / (-np.diag(P))).astype(np.float32)
    B[np.diag_indices_from(B)] = 0
    del G, P
    recent = hist.loc[hist.last_watch_dt >= ph.cutoff - np.timedelta64(7, "D")]
    hot = recent.item_id.value_counts().reindex(ph.film_ids[warm], fill_value=0).to_numpy(np.float32)
    hot = np.log1p(hot)
    hot_z = (hot - hot.mean()) / hot.std()
    rows = np.searchsorted(users_all, ph.user_ids)
    ids = np.full((len(rows), L), -1, np.int64)
    vals = np.full((len(rows), L), -np.inf, np.float32)
    for start in range(0, len(rows), 4000):
        xb = X[rows[start:start + 4000]]
        s = (xb @ B)
        s = (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 1e-9)
        s = s + HOT_WEIGHT * hot_z[None, :]
        s[xb.nonzero()] = -np.inf
        part = np.argpartition(-s, L, axis=1)[:, :L]
        ps = np.take_along_axis(s, part, 1)
        order = np.argsort(-ps, axis=1, kind="stable")
        part = np.take_along_axis(part, order, 1)
        ids[start:start + 4000] = ph.film_ids[warm][part]
        vals[start:start + 4000] = np.take_along_axis(ps, order, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, user_ids=ph.user_ids, top100_ids=ids, top100_scores=vals,
             meta=json.dumps({"model": "proxy EASE(2000)+0.3*hot7 (z per user)", "phase": name,
                              "cohort_sha256": ph.cohort_hash()}))
    log(f"saved {out}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["val", "test"]:
        run(n)
