"""M5: learned ranker over all cold-film signals (LightGBM lambdarank, CPU), with a logistic-regression
alternative.  Trained on the pseudo cold-start folds C1..C4 (inside train), selected on val, and for the
test phase retrained on C1..C4 + val with the locked settings.

Features per (user, cold film):
  M1 per node type (7) + M1 total + its within-user z-score; genre-only; PPR (alpha .15, beta .5);
  M2 embedding profile cosine and top-3 mean (if embeddings exist); popularity prior (film level) and its
  rank among candidates; film year / n_attr / age rating; user history length, mean year of history,
  share of 2020+ films in history, |film year - user mean year|.
"""

from __future__ import annotations

import numpy as np

from features import TYPES
from popprior import prior_for_phase
from scorers import zrow

M1_START = {"genre": 1, "country": 0.5, "director": 4, "actor": 2, "keyword": 1, "decade": 0.5, "age": 0.25}
M1_STRUCT = dict(half_life=None, idf_power=1.0, pct="soft", norm=0.5)


def rank_within(m: np.ndarray) -> np.ndarray:
    """0 = best, per row, scaled to [0,1]."""
    order = np.argsort(-m, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(m.shape[1])[None, :].repeat(m.shape[0], 0), axis=1)
    return (ranks / max(m.shape[1] - 1, 1)).astype(np.float32)


def signal_matrices(fold, ppr=None, embeddings: dict | None = None) -> dict:
    """All per-(user, candidate) signals for a Fold, cached on the fold."""
    ctx, rows = fold.ctx, fold.rows

    def build():
        out = {}
        comp = fold.components(M1_STRUCT["half_life"], M1_STRUCT["idf_power"], M1_STRUCT["pct"])
        norm = np.power(np.maximum(ctx.n_attr[ctx.cand], 1.0), M1_STRUCT["norm"])[None, :]
        for t, c in comp.items():
            out[f"m1_{t}"] = c / norm
        m1 = fold.m1(M1_START, **M1_STRUCT)
        out["m1_total"] = m1
        out["m1_z"] = zrow(m1)
        out["m1_rank"] = rank_within(m1)
        out["genre_only"] = ctx.genre_only(rows)
        prior = prior_for_phase(ctx.attrs, fold.phase)[ctx.cand]
        out["pop_prior"] = ctx.constant(rows, prior)
        out["pop_prior_rank"] = rank_within(out["pop_prior"][:1]).repeat(len(rows), 0)
        if ppr is not None:
            p = fold.cached(("ppr", 0.15), lambda: ppr.cold_scores(ctx, rows, 0.15, 0.0))
            out["ppr"] = p / np.power(np.maximum(ppr.degree[ctx.cand], 1e-9), 0.5)[None, :]
        return out

    sig = dict(fold.cached("signals", build))
    for key, emb in (embeddings or {}).items():
        sig[f"emb_{key}_profile"] = fold.cached(("emb_p", key), lambda emb=emb: ctx.embed_profile(rows, emb, pct_weight="soft"))
        sig[f"emb_{key}_top3"] = fold.cached(("emb_t", key), lambda emb=emb: ctx.embed_topm(rows, emb, 3))
        sig[f"emb_{key}_z"] = zrow(sig[f"emb_{key}_profile"])
    # film / user side information
    ph = fold.phase
    year = ctx.year[ctx.cand]
    hist_len = np.diff(ph.hist_ptr)[rows].astype(np.float32)
    uyear = np.array([ctx.year[ph.hist_cols[ph.hist_ptr[r]:ph.hist_ptr[r + 1]]].mean() for r in rows], np.float32)
    u2020 = np.array([(ctx.year[ph.hist_cols[ph.hist_ptr[r]:ph.hist_ptr[r + 1]]] >= 2020).mean() for r in rows], np.float32)
    n, m = len(rows), len(ctx.cand)
    sig["film_year"] = np.tile(year, (n, 1))
    sig["film_n_attr"] = np.tile(ctx.n_attr[ctx.cand], (n, 1))
    sig["user_log_hist"] = np.repeat(np.log1p(hist_len)[:, None], m, 1)
    sig["user_mean_year"] = np.repeat(uyear[:, None], m, 1)
    sig["user_share_2020"] = np.repeat(u2020[:, None], m, 1)
    sig["year_gap"] = np.abs(year[None, :] - uyear[:, None])
    return sig


def design(fold, names: list[str], sig: dict):
    n, m = len(fold.rows), len(fold.ctx.cand)
    X = np.stack([sig[k].reshape(-1) for k in names], axis=1).astype(np.float32)
    cand = fold.ctx.cand_ids
    y = np.zeros((n, m), np.float32)
    pos = {c: j for j, c in enumerate(cand.tolist())}
    for i, r in enumerate(fold.rows):
        for film in fold.phase.labels_new[r]:
            if film in pos:
                y[i, pos[film]] = 1
    return X, y.reshape(-1), np.full(n, m)


def train_lgbm(folds, names, sigs, seed=0, params=None):
    import lightgbm as lgb
    Xs, ys, gs = zip(*(design(f, names, s) for f, s in zip(folds, sigs)))
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    p = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, lambdarank_truncation_level=20,
             random_state=seed, verbose=-1, n_jobs=4)
    p.update(params or {})
    model = lgb.LGBMRanker(**p)
    model.fit(X, y, group=g)
    return model


def train_logistic(folds, names, sigs, neg_per_user=50, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for f, s in zip(folds, sigs):
        X, y, g = design(f, names, s)
        m = g[0]
        keep = []
        for u in range(len(g)):
            idx = np.arange(u * m, (u + 1) * m)
            posi = idx[y[idx] > 0]
            neg = rng.choice(idx[y[idx] == 0], min(neg_per_user, m - len(posi)), replace=False)
            keep.append(np.concatenate([posi, neg]))
        keep = np.concatenate(keep)
        Xs.append(X[keep]); ys.append(y[keep])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(np.vstack(Xs), np.concatenate(ys))
    return model


def predict(model, fold, names, sig) -> np.ndarray:
    X, _, g = design(fold, names, sig)
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)[:, 1]
    else:
        s = model.predict(X)
    return s.reshape(len(fold.rows), -1).astype(np.float32)
