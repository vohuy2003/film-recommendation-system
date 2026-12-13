"""The locked cold-film member: score = z(M1) + w_emb * z(cos(bge profile, film)) + w_pop * z(pop prior).

z() is per user over the candidate films (ranking), and a second, *absolute* version of the same mix
(global z over all users x films) is returned as `gate`: comparable across users, used for the
threshold that decides whether a user gets a cold film in the main top 10 at all.
"""

from __future__ import annotations

import numpy as np

from embed import load_embeddings
from popprior import prior_for_phase
from ranker import M1_START, M1_STRUCT
from scorers import Context, zrow

LOCKED = {"m1_weights": M1_START, **M1_STRUCT, "emb": "bge", "w_emb": 1.0, "w_pop": 1.0}


def gz(m: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = m if ref is None else ref
    return ((m - ref.mean()) / max(ref.std(), 1e-9)).astype(np.float32)


def member_scores(ctx: Context, rows: np.ndarray, cfg: dict = LOCKED, batch: int = 20000):
    emb = load_embeddings(cfg["emb"])
    prior = prior_for_phase(ctx.attrs, ctx.phase)[ctx.cand]
    hist_len = np.diff(ctx.phase.hist_ptr)[rows].astype(np.float32)
    parts = {"m1": [], "emb": []}
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        parts["m1"].append(ctx.metapath(r, cfg["m1_weights"], cfg["half_life"], cfg["idf_power"], cfg["norm"], cfg["pct"]))
        parts["emb"].append(ctx.embed_profile(r, emb, half_life=cfg["half_life"], pct_weight=cfg["pct"]))
    m1 = np.vstack(parts["m1"])
    em = np.vstack(parts["emb"])
    pop = np.tile(prior, (len(rows), 1))
    rank_score = zrow(m1) + cfg["w_emb"] * zrow(em) + cfg["w_pop"] * zrow(pop)
    m1_abs = np.log1p(m1 / np.maximum(hist_len, 1)[:, None])        # per-history-film affinity
    gate = gz(m1_abs) + cfg["w_emb"] * gz(em) + cfg["w_pop"] * gz(pop)
    return rank_score.astype(np.float32), gate.astype(np.float32)
