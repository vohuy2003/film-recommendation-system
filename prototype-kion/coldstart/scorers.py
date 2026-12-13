"""Scorers for cold films.  Every scorer returns a dense float32 matrix (cohort rows x cold candidates).

M0  baselines: random, newest release_year, genre-only (old demo), popularity prior (non-personal)
M1  content kNN over meta-paths: Σ_j decay_j Σ_{a ∈ A(i)∩A(j)} w_type(a)·idf(a)^p / n_attr(i)^0.5
M2  description embeddings: cosine to the user's decayed mean profile, or mean of top-m similarities
M4  CF transfer: content neighbours of the cold film weighted by the ensemble's top-100 for the user
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import Phase, load_items
from features import TYPES, AttributeTable


def zrow(m: np.ndarray) -> np.ndarray:
    """Per-user z-score (rows), safe for constant rows."""
    mu = m.mean(axis=1, keepdims=True)
    sd = m.std(axis=1, keepdims=True)
    return ((m - mu) / np.where(sd > 1e-9, sd, 1.0)).astype(np.float32)


class Context:
    """Phase + attribute table + candidate set, shared by all scorers."""

    def __init__(self, phase: Phase, attrs: AttributeTable, candidates="realistic"):
        self.phase, self.attrs = phase, attrs
        assert np.array_equal(attrs.film_ids, phase.film_ids)
        if isinstance(candidates, np.ndarray):          # custom boolean mask over film_ids (demo shelf)
            mask = candidates
        else:
            mask = phase.cold if candidates == "realistic" else phase.new
        self.cand = np.flatnonzero(mask)                      # film column indices
        self.cand_ids = phase.film_ids[self.cand]
        items = load_items().set_index("item_id").loc[phase.film_ids]
        self.year = items.release_year.fillna(1990).to_numpy(np.float32)
        self.n_attr = np.asarray(attrs.binary.sum(axis=1)).ravel().astype(np.float32)

    # ---------------- M0 ----------------
    def random(self, rows: np.ndarray, seed: int = 0) -> np.ndarray:
        return np.random.default_rng(seed).random((len(rows), len(self.cand))).astype(np.float32)

    def newest(self, rows: np.ndarray) -> np.ndarray:
        return np.tile(self.year[self.cand], (len(rows), 1))

    def genre_only(self, rows: np.ndarray) -> np.ndarray:
        """Old demo idea: user's genre counts · cold film genres (+ tiny recency tie-break)."""
        g = self.attrs.binary[:, self.attrs.type_mask("genre")]
        prof = self.phase.history_matrix(rows) @ g
        s = np.asarray((prof @ g[self.cand].T).todense(), np.float32)
        return s + 1e-4 * (self.year[self.cand] - 1900)[None, :]

    def constant(self, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Non-personal score over candidates (e.g. popularity prior)."""
        return np.tile(values.astype(np.float32), (len(rows), 1))

    # ---------------- M1 ----------------
    def profile(self, rows, half_life=None, pct_weight="none") -> sp.csr_matrix:
        return self.phase.history_matrix(rows, half_life=half_life, pct_weight=pct_weight)

    def metapath(self, rows, weights: dict, half_life=None, idf_power=1.0, norm=0.5,
                 pct_weight="none", hist: sp.csr_matrix | None = None) -> np.ndarray:
        hist = self.profile(rows, half_life, pct_weight) if hist is None else hist
        wmat = self.attrs.weighted(weights, idf_power)
        user_attr = hist @ self.attrs.binary                       # users x attrs (decayed counts)
        s = np.asarray((user_attr @ wmat[self.cand].T).todense(), np.float32)
        return s / np.power(np.maximum(self.n_attr[self.cand], 1.0), norm)[None, :]

    def metapath_by_type(self, rows, half_life=None, idf_power=1.0, pct_weight="none") -> dict:
        """One M1 component per node type (unnormalised), for ablations and the learned ranker."""
        hist = self.profile(rows, half_life, pct_weight)
        user_attr = hist @ self.attrs.binary
        out = {}
        for t in TYPES:
            m = self.attrs.type_mask(t)
            if not m.any():
                continue
            col = np.where(m, np.power(self.attrs.idf, idf_power), 0).astype(np.float32)
            wmat = (self.attrs.binary[self.cand] @ sp.diags(col)).tocsr()
            out[t] = np.asarray((user_attr @ wmat.T).todense(), np.float32)
        return out

    # ---------------- M2 ----------------
    def embed_profile(self, rows, emb: np.ndarray, half_life=None, pct_weight="none") -> np.ndarray:
        hist = self.profile(rows, half_life, pct_weight)
        prof = hist @ emb
        prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-9)
        return (prof @ emb[self.cand].T).astype(np.float32)

    def embed_topm(self, rows, emb: np.ndarray, m: int = 3, half_life=None) -> np.ndarray:
        """Mean of the m largest similarities between the cold film and the films in the history."""
        ph = self.phase
        ec = emb[self.cand]
        out = np.empty((len(rows), len(self.cand)), np.float32)
        for k, r in enumerate(rows):
            a, b = ph.hist_ptr[r], ph.hist_ptr[r + 1]
            sims = emb[ph.hist_cols[a:b]] @ ec.T                   # hist x cand
            if half_life:
                sims = sims * np.power(0.5, ph.hist_age[a:b] / half_life)[:, None]
            mm = min(m, sims.shape[0])
            top = np.partition(sims, sims.shape[0] - mm, axis=0)[-mm:]
            out[k] = top.mean(axis=0)
        return out

    # ---------------- M4 ----------------
    def neighbour_matrix(self, sim_items: np.ndarray, k: int = 20) -> sp.csr_matrix:
        """films(warm) x cold sparse: for each cold film its k most similar WARM films (by cosine of
        the given item representation, rows L2-normalised)."""
        warm = np.flatnonzero(self.phase.warm)
        s = sim_items[warm] @ sim_items[self.cand].T              # warm x cand
        idx = np.argpartition(-s, k - 1, axis=0)[:k]               # k x cand
        rows_ = warm[idx.ravel(order="F")]
        cols = np.repeat(np.arange(len(self.cand)), k)
        vals = np.maximum(s[idx, np.arange(len(self.cand))[None, :]].ravel(order="F"), 0)
        return sp.csr_matrix((vals, (rows_, cols)), shape=(len(self.phase.film_ids), len(self.cand)))

    def cf_transfer(self, rows, top_ids: np.ndarray, neigh: sp.csr_matrix, rank_decay: float = 20.0) -> np.ndarray:
        """top_ids: (len(rows), L) ensemble ranking (film ids, -1 padded) for the same users."""
        n, L = top_ids.shape
        cols = np.searchsorted(self.phase.film_ids, np.maximum(top_ids, 0))
        w = (1.0 / (1.0 + np.arange(L) / rank_decay)).astype(np.float32)
        vals = np.where(top_ids >= 0, w[None, :], 0).ravel()
        user_film = sp.csr_matrix((vals, (np.repeat(np.arange(n), L), cols.ravel())),
                                  shape=(n, len(self.phase.film_ids)))
        return np.asarray((user_film @ neigh).todense(), np.float32)


def item_vectors_from_attrs(attrs: AttributeTable, weights: dict, idf_power=1.0) -> np.ndarray:
    """Dense L2-normalised film vectors from weighted attributes (for film-film content similarity)."""
    m = attrs.weighted(weights, idf_power)
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    m = sp.diags(1 / np.maximum(norms, 1e-9)) @ m
    return m.tocsr()
