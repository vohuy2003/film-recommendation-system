"""Popularity prior for cold films: predict how many people will watch a film in its first 10 days
on the platform, from metadata only.  Non-personal, used as M0 baseline and as a ranker feature.

Training rows come from weekly pseudo-cutoffs strictly before (phase cutoff - 10 days), so the target
window never overlaps the evaluation window of the phase.  For each pseudo-cutoff c: every film with no
event before c is a row; target = log1p(distinct viewers in [c, c+10 days)); features are computed
from metadata plus the history before c ("fame" of its director / actors / keywords / genres).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import CACHE, load_events, load_items, log
from features import TYPES, AttributeTable

HORIZON = pd.Timedelta(days=10)
FAME_TYPES = ("genre", "country", "director", "actor", "keyword", "decade", "age", "collection")


def film_static_features(attrs: AttributeTable) -> tuple[np.ndarray, list[str]]:
    items = load_items().set_index("item_id").loc[attrs.film_ids]
    year = items.release_year.fillna(1990).to_numpy(np.float32)
    feats = [year, (year >= 2020).astype(np.float32), items.age_rating.fillna(16).to_numpy(np.float32),
             items.description.fillna("").str.split().str.len().to_numpy(np.float32),
             items.actors_translated.isna().to_numpy(np.float32)]
    names = ["release_year", "is_2020plus", "age_rating", "desc_words", "no_actors"]
    for t in ("genre", "country"):
        m = attrs.type_mask(t)
        top = np.argsort(-attrs.df * m)[:25 if t == "genre" else 12]
        for j in top:
            if m[j]:
                feats.append(attrs.binary[:, j].toarray().ravel().astype(np.float32))
                names.append(attrs.names[j])
    return np.vstack(feats).T, names


def fame_features(attrs: AttributeTable, history: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[np.ndarray, list[str]]:
    """Per film: mean and max over its attributes of log1p(views of warm films sharing the attribute),
    using all history before the cutoff and the last 30 days separately."""
    ids = attrs.film_ids
    out, names = [], []
    for label, frame in (("all", history), ("30d", history.loc[history.last_watch_dt >= cutoff - pd.Timedelta(days=30)])):
        views = frame.item_id.value_counts().reindex(ids, fill_value=0).to_numpy(np.float32)
        lv = np.log1p(views)
        warm = (views > 0).astype(np.float32)
        for t in FAME_TYPES:
            m = attrs.type_mask(t)
            if not m.any():
                continue
            b = attrs.binary[:, m]
            attr_sum = b.T @ lv
            attr_cnt = b.T @ warm
            attr_mean = np.where(attr_cnt > 0, attr_sum / np.maximum(attr_cnt, 1), 0).astype(np.float32)
            n = np.asarray(b.sum(axis=1)).ravel()
            mean = np.where(n > 0, (b @ attr_mean) / np.maximum(n, 1), 0)
            mx = np.asarray(b.multiply(attr_mean[None, :]).max(axis=1).todense()).ravel()
            out += [mean, mx]
            names += [f"fame_{label}_{t}_mean", f"fame_{label}_{t}_max"]
    return np.vstack(out).T.astype(np.float32), names


def training_rows(attrs: AttributeTable, until: pd.Timestamp, start: str = "2021-04-10", step_days: int = 7):
    events = load_events()
    first = events.groupby("item_id").last_watch_dt.min().reindex(attrs.film_ids)
    static, s_names = film_static_features(attrs)
    X, y, groups = [], [], []
    c = pd.Timestamp(start)
    while c + HORIZON <= until:
        hist = events.loc[events.last_watch_dt < c]
        cold = ~(first < c).to_numpy()
        win = events.loc[(events.last_watch_dt >= c) & (events.last_watch_dt < c + HORIZON)]
        viewers = win.item_id.value_counts().reindex(attrs.film_ids, fill_value=0).to_numpy(np.float32)
        fame, f_names = fame_features(attrs, hist, c)
        # rows = films that go on the shelf in this window (first event inside it): the platform knows its
        # own release dates, Kion does not, so the first view date stands in for the shelf date
        rows = cold & (viewers > 0)
        X.append(np.hstack([static, fame])[rows])
        y.append(np.log1p(viewers[rows]))
        groups.append(np.full(rows.sum(), len(groups)))
        c += pd.Timedelta(days=step_days)
    return np.vstack(X), np.concatenate(y), np.concatenate(groups), s_names + f_names


def fit_prior(attrs: AttributeTable, cutoff: pd.Timestamp, seed: int = 0):
    import lightgbm as lgb
    X, y, g, names = training_rows(attrs, cutoff)
    log(f"pop prior: {len(y)} training rows (new films) from {g.max() + 1} pseudo-cutoffs")
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                              verbose=-1, n_jobs=4)
    model.fit(X, y)
    return model, names


def predict_prior(model, attrs: AttributeTable, history: pd.DataFrame, cutoff: pd.Timestamp) -> np.ndarray:
    static, _ = film_static_features(attrs)
    fame, _ = fame_features(attrs, history, cutoff)
    return model.predict(np.hstack([static, fame])).astype(np.float32)


def prior_for_phase(attrs: AttributeTable, phase, tag: str = "base") -> np.ndarray:
    """Predicted log1p(first-10-day viewers) for all films, trained only before phase.cutoff - 10 days."""
    path = CACHE / f"popprior_{tag}_{phase.name}.npy"
    if path.exists():
        return np.load(path)
    model, _ = fit_prior(attrs, phase.cutoff)
    pred = predict_prior(model, attrs, phase.history, phase.cutoff)
    np.save(path, pred)
    return pred
