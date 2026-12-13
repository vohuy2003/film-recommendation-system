"""M3: Personalized PageRank (random walk with restart) on the film-attribute graph.

Bipartite graph films <-> attributes with edge weight w_type * idf.  A walker starts at the films in the
user's history (restart distribution s, time-decayed), alternates film -> attribute -> film, and with
probability alpha jumps back to s.  Only film steps are kept (two hops per iteration), so this is the
classic ItemRank / Pixie style walk restricted to content edges; the cold film's score is its visit
probability, optionally divided by degree^beta to damp hub films.

Batch implementation with sparse matrices; neo4j_coldstart.py checks it against gds.pageRank with
sourceNodes on a sample of users.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from features import AttributeTable

DEFAULT_WEIGHTS = {"genre": 1, "country": 0.5, "director": 4, "actor": 2, "keyword": 1, "decade": 0.5, "age": 0.25}


class PPR:
    def __init__(self, attrs: AttributeTable, weights: dict = DEFAULT_WEIGHTS, idf_power: float = 1.0):
        W = attrs.weighted(weights, idf_power).tocsr()
        W.eliminate_zeros()
        f_deg = np.asarray(W.sum(axis=1)).ravel()
        a_deg = np.asarray(W.sum(axis=0)).ravel()
        self.R1 = (sp.diags(1 / np.maximum(f_deg, 1e-12)) @ W).tocsr()          # film -> attr
        self.R2 = (sp.diags(1 / np.maximum(a_deg, 1e-12)) @ W.T).tocsr()        # attr -> film
        self.degree = f_deg

    def scores(self, seeds: sp.csr_matrix, alpha: float = 0.3, iters: int = 15) -> np.ndarray:
        """seeds: users x films (non-negative). Returns users x films visit probabilities."""
        s = seeds.toarray().astype(np.float32)
        s /= np.maximum(s.sum(axis=1, keepdims=True), 1e-12)
        x = s.copy()
        R1T, R2T = self.R1.T.tocsr(), self.R2.T.tocsr()
        for _ in range(iters):
            xa = (R1T @ x.T)                    # attrs x users
            xf = (R2T @ xa).T                    # users x films
            x = (1 - alpha) * xf + alpha * s
        return x

    def cold_scores(self, ctx, rows, alpha=0.3, beta=0.0, half_life=None, iters=15, batch=4000) -> np.ndarray:
        out = np.empty((len(rows), len(ctx.cand)), np.float32)
        damp = np.power(np.maximum(self.degree[ctx.cand], 1e-9), beta)
        for start in range(0, len(rows), batch):
            r = rows[start:start + batch]
            seeds = ctx.phase.history_matrix(r, half_life=half_life, pct_weight="soft")
            out[start:start + len(r)] = self.scores(seeds, alpha, iters)[:, ctx.cand] / damp[None, :]
        return out
