"""Shared data, phases, cohorts and metrics for the item cold-start member (thành viên "phim mới").

Definitions (see coldstart-plan/KE_HOACH_PHIM_MOI_GRAPH.md):
  * A phase has a cutoff C (history = film events dated < C) and an evaluation window [C, end].
  * warm catalog  = films with at least one event before C (equals the protocol catalog: 11,531 / 11,718).
  * cold candidates (realistic, main) = every film in items_en.csv with no event before C.
  * new films (labels) = films whose FIRST event falls inside the window.
  * full cohort = protocol rule (lightgcn_data.prepare_split): >= 3 history films and >= 1 window film
    inside the warm catalog.  cold cohort = full-cohort users that watched >= 1 new film in the window.

Phases: val (C = 2021-08-05, window to 2021-08-14), test (C = 2021-08-15, window to 2021-08-22) and
pseudo cold-start folds C1..C4 that live entirely inside the training period (used for tuning only).

Only numpy / pandas / scipy here; no torch.  Nothing in this package writes outside
prototype-kion/results/coldstart/.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent
ROOT = PROTO.parent
DATA = Path(os.environ.get("KION_ZIP", ROOT / "data" / "kion-learning" / "data_en.zip"))
OUT = PROTO / "results" / "coldstart"
CACHE = OUT / "cache"
K = 10
MIN_HISTORY = 3
DISCOUNTS = 1.0 / np.log2(np.arange(2, K + 2))

PHASES = {
    # name: (cutoff, last window day inclusive)
    "val": ("2021-08-05", "2021-08-14"),
    "test": ("2021-08-15", "2021-08-22"),
    "C1": ("2021-07-26", "2021-08-04"),
    "C2": ("2021-07-16", "2021-07-25"),
    "C3": ("2021-07-06", "2021-07-15"),
    "C4": ("2021-06-26", "2021-07-05"),
}
EXPECTED_WARM = {"val": 11_531, "test": 11_718}
TUNE_FOLDS = ("C1", "C2", "C3", "C4")


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ----------------------------------------------------------------------------------------------
# Raw data (cached as pickle so later stages start in seconds)
# ----------------------------------------------------------------------------------------------

def load_items() -> pd.DataFrame:
    path = CACHE / "films.pkl"
    if path.exists():
        return pd.read_pickle(path)
    with zipfile.ZipFile(DATA) as archive, archive.open("data_en/items_en.csv") as source:
        items = pd.read_csv(source)
    items = items.drop(columns=[c for c in items.columns if c.startswith("Unnamed")])
    films = items.loc[items.content_type.eq("film")].drop_duplicates("item_id")
    films = films.sort_values("item_id").reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    films.to_pickle(path)
    return films


def load_events() -> pd.DataFrame:
    """Film events: user_id, item_id, last_watch_dt, watched_pct (NaN -> 0), total_dur."""
    path = CACHE / "film_events.pkl"
    if path.exists():
        return pd.read_pickle(path)
    films = set(load_items().item_id.tolist())
    parts = []
    with zipfile.ZipFile(DATA) as archive, archive.open("data_en/interactions.csv") as source:
        for chunk in pd.read_csv(source, usecols=["user_id", "item_id", "last_watch_dt", "total_dur", "watched_pct"],
                                 dtype={"user_id": np.int32, "item_id": np.int32, "total_dur": np.int64,
                                        "watched_pct": np.float32},
                                 parse_dates=["last_watch_dt"], chunksize=500_000):
            parts.append(chunk.loc[chunk.item_id.isin(films)])
    events = pd.concat(parts, ignore_index=True)
    events["watched_pct"] = events.watched_pct.fillna(0).astype(np.float32)
    if events.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-film pairs")
    events.to_pickle(path)
    return events


def first_seen(events: pd.DataFrame) -> pd.Series:
    return events.groupby("item_id").last_watch_dt.min()


# ----------------------------------------------------------------------------------------------
# Phase
# ----------------------------------------------------------------------------------------------

@dataclass
class Phase:
    name: str
    cutoff: pd.Timestamp
    end: pd.Timestamp
    film_ids: np.ndarray            # all 12,002 films (sorted) = column space of every matrix here
    warm: np.ndarray                # bool over film_ids
    cold: np.ndarray                # bool over film_ids (realistic candidates)
    new: np.ndarray                 # bool over film_ids (first event inside window)
    history: pd.DataFrame           # events before cutoff
    window: pd.DataFrame            # events inside window
    user_ids: np.ndarray            # full cohort (sorted)
    labels_warm: list               # per cohort user: set of warm film ids watched in window
    labels_new: list                # per cohort user: set of new film ids watched in window
    hist_ptr: np.ndarray = field(repr=False, default=None)   # CSR over cohort users -> history rows
    hist_cols: np.ndarray = field(repr=False, default=None)  # film column index
    hist_age: np.ndarray = field(repr=False, default=None)   # days before cutoff
    hist_pct: np.ndarray = field(repr=False, default=None)   # watched_pct
    counts: dict = field(default_factory=dict)

    @property
    def cold_ids(self) -> np.ndarray:
        return self.film_ids[self.cold]

    @property
    def cold_cohort(self) -> np.ndarray:
        """Row positions (into user_ids) of cohort users that watched >= 1 new film."""
        return np.flatnonzero(np.fromiter((len(s) > 0 for s in self.labels_new), bool, len(self.labels_new)))

    def cohort_hash(self) -> str:
        return hashlib.sha256(self.user_ids.astype("<i8").tobytes()).hexdigest()

    def history_matrix(self, rows: np.ndarray | None = None, half_life: float | None = None,
                       pct_weight: str = "none") -> sp.csr_matrix:
        """users x films CSR with time-decay (and optional watched_pct) weights for cohort rows."""
        rows = np.arange(len(self.user_ids)) if rows is None else np.asarray(rows)
        starts, stops = self.hist_ptr[rows], self.hist_ptr[rows + 1]
        lengths = stops - starts
        idx = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)]) if len(rows) else np.empty(0, int)
        weights = np.ones(len(idx), np.float32)
        if half_life:
            weights *= np.power(0.5, self.hist_age[idx] / half_life).astype(np.float32)
        if pct_weight == "soft":
            weights *= (0.3 + 0.7 * np.clip(self.hist_pct[idx], 0, 100) / 100).astype(np.float32)
        indptr = np.concatenate(([0], np.cumsum(lengths)))
        return sp.csr_matrix((weights, self.hist_cols[idx], indptr), shape=(len(rows), len(self.film_ids)))

    def seen_sets(self, rows: np.ndarray) -> list:
        return [set(self.film_ids[self.hist_cols[self.hist_ptr[r]:self.hist_ptr[r + 1]]].tolist()) for r in rows]


def build_phase(name: str, verbose: bool = True) -> Phase:
    cache = CACHE / f"phase_{name}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    start = time.perf_counter()
    cutoff, last = map(pd.Timestamp, PHASES[name])
    items, events = load_items(), load_events()
    film_ids = items.item_id.to_numpy(np.int64)
    history = events.loc[events.last_watch_dt.lt(cutoff)]
    window = events.loc[events.last_watch_dt.ge(cutoff) & events.last_watch_dt.le(last)]
    first = first_seen(events)
    warm_ids = np.unique(history.item_id.to_numpy())
    new_ids = first.index[(first >= cutoff) & (first <= last)].to_numpy()
    warm = np.isin(film_ids, warm_ids)
    new = np.isin(film_ids, new_ids)
    cold = ~warm
    assert not (warm & new).any()
    if name in EXPECTED_WARM and warm.sum() != EXPECTED_WARM[name]:
        raise AssertionError(f"warm catalog {warm.sum()} != protocol {EXPECTED_WARM[name]}")

    hist_counts = history.groupby("user_id").size()
    eligible = hist_counts.index[hist_counts >= MIN_HISTORY]
    win = window.loc[window.user_id.isin(eligible)]
    win_warm = win.loc[win.item_id.isin(warm_ids)]
    user_ids = np.sort(win_warm.user_id.unique()).astype(np.int64)
    pos = pd.Series(np.arange(len(user_ids)), index=user_ids)
    labels_warm = [set() for _ in user_ids]
    labels_new = [set() for _ in user_ids]
    for u, i in zip(win_warm.user_id.to_numpy(), win_warm.item_id.to_numpy()):
        labels_warm[pos[u]].add(int(i))
    win_new = win.loc[win.item_id.isin(new_ids) & win.user_id.isin(user_ids)]
    for u, i in zip(win_new.user_id.to_numpy(), win_new.item_id.to_numpy()):
        labels_new[pos[u]].add(int(i))

    h = history.loc[history.user_id.isin(user_ids)].sort_values(["user_id", "last_watch_dt", "item_id"])
    counts_u = h.groupby("user_id").size().reindex(user_ids).to_numpy()
    hist_ptr = np.concatenate(([0], np.cumsum(counts_u))).astype(np.int64)
    hist_cols = np.searchsorted(film_ids, h.item_id.to_numpy()).astype(np.int32)
    hist_age = ((cutoff - h.last_watch_dt).dt.days.to_numpy()).astype(np.float32)
    hist_pct = h.watched_pct.to_numpy(np.float32)

    phase = Phase(name, cutoff, last, film_ids, warm, cold, new, history, window, user_ids,
                  labels_warm, labels_new, hist_ptr, hist_cols, hist_age, hist_pct)
    cc = phase.cold_cohort
    phase.counts = {
        "phase": name, "cutoff": str(cutoff.date()), "window_end": str(last.date()),
        "films": len(film_ids), "warm": int(warm.sum()), "cold_candidates": int(cold.sum()),
        "new_films": int(new.sum()), "new_films_ge5_viewers": int((win.loc[win.item_id.isin(new_ids)]
                                                                     .groupby("item_id").size() >= 5).sum()),
        "full_cohort_users": len(user_ids), "cold_cohort_users": int(len(cc)),
        "cold_cohort_new_positives": int(sum(len(phase.labels_new[r]) for r in cc)),
        "window_share_on_new": round(float(window.item_id.isin(new_ids).mean()), 4),
        "cohort_sha256": phase.cohort_hash(),
        "seconds": round(time.perf_counter() - start, 1),
    }
    if verbose:
        log(f"phase {name}:", json.dumps(phase.counts))
    pd.to_pickle(phase, cache)
    return phase


# ----------------------------------------------------------------------------------------------
# Metrics: identical to prototype-kion/mult_vae_trainval.metrics (project's shared metric), plus
# HitRate@10, per-user NDCG (for paired bootstrap / Wilcoxon) and coverage.
# ----------------------------------------------------------------------------------------------

def metrics(recommendations: np.ndarray, labels: list, n_catalog: int | None = None,
            popularity: dict | None = None) -> dict:
    rows = [(r, truth) for r, truth in zip(recommendations, labels, strict=True) if truth]
    recall_old = recall_new = precision = ndcg = 0.0
    hits_total = any_hit = 0
    for ranked, truth in rows:
        hits = np.isin(ranked, tuple(truth))
        h = int(hits.sum())
        hits_total += h
        any_hit += h > 0
        recall_old += h / len(truth)
        recall_new += h / min(K, len(truth))
        precision += h / K
        ndcg += hits[:K] @ DISCOUNTS[:len(hits[:K])] / DISCOUNTS[:min(K, len(truth))].sum()
    n = max(len(rows), 1)
    out = {"users": len(rows), "recall_at_10_old": recall_old / n, "recall_at_10_min_k": recall_new / n,
           "precision_at_10": precision / n, "ndcg_at_10": ndcg / n, "hitrate_at_10": any_hit / n,
           "hits": hits_total}
    if n_catalog:
        out["coverage_at_10"] = len(np.unique(recommendations[recommendations >= 0])) / n_catalog
    return out


def per_user_ndcg(recommendations: np.ndarray, labels: list) -> np.ndarray:
    """NDCG@10 per user (NaN where the user has no positives)."""
    out = np.full(len(labels), np.nan)
    for r, (ranked, truth) in enumerate(zip(recommendations, labels)):
        if truth:
            hits = np.isin(ranked[:K], tuple(truth))
            out[r] = hits @ DISCOUNTS[:len(hits)] / DISCOUNTS[:min(K, len(truth))].sum()
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Mean difference a - b over users with values, with a 95% percentile bootstrap CI."""
    mask = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[mask]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    return {"users": int(len(d)), "mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                                       float(np.percentile(boots, 97.5))]}


def topk(scores: np.ndarray, ids: np.ndarray, k: int = K, tie: np.ndarray | None = None) -> np.ndarray:
    """Top-k ids per row by score desc, then tie (desc), then id asc. -inf rows padded with -1."""
    n, m = scores.shape
    k = min(k, m)
    if tie is None:
        tie = np.zeros(m)
    # composite key: lexsort over (id asc, tie desc, score desc) -- do per row on a partition shortlist
    out = np.full((n, k), -1, np.int64)
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k] if m > k else np.tile(np.arange(m), (n, 1))
    for r in range(n):
        cand = part[r]
        s = scores[r, cand]
        kth = s.min()
        # include all ties with the kth value to keep the ordering deterministic
        cand = np.flatnonzero(scores[r] >= kth) if np.isfinite(kth) else cand[np.isfinite(s)]
        order = np.lexsort((ids[cand], -tie[cand], -scores[r, cand]))[:k]
        chosen = cand[order]
        chosen = chosen[np.isfinite(scores[r, chosen])]
        out[r, :len(chosen)] = ids[chosen]
    return out
