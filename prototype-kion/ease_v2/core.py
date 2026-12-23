"""Shared scoring and EASE fitting for the v2 study.

* score(): common metric function = mult_vae_trainval.metrics() (+ per-user NDCG for paired CIs).
* topk(): vectorised exact top-K; order = score desc, popularity desc, item id asc (same as
  ranking_core.rank_items with tie_break=item_counts); verified 100% against rank_items in phase0.
* Fitter: closed-form EASE per lambda, re-using the existing float32 POTRF/POTRI routines from ease.py
  (so the numerics equal the old results), Gram cached per fold.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm import tqdm

from data import HERE, OUT, PROTO, Fold  # noqa: F401  (sets sys.path)
import ease  # noqa: E402
from lightgcn_data import K  # noqa: E402
from mult_vae_trainval import DISCOUNTS, metrics  # noqa: E402

CACHE = OUT / "cache"
USER_CHUNK = 8192
SCORE_BLOCK = ease.SCORE_BLOCK
THREADS = ease.THREADS


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_ram(need_mib: float = 650, need_swap_mib: float = 1024):
    state = ease.memory()
    if state["system_available_ram_mib"] < need_mib or state["system_free_swap_mib"] < need_swap_mib:
        raise MemoryError(f"Not enough free RAM/page file: {state}")
    return state


# ---------------------------------------------------------------- scoring ---------------------------------
def score(recommendations: np.ndarray, labels: list[set], per_user: bool = False) -> dict:
    """Common metric: mult_vae_trainval.metrics() (users with empty labels skipped)."""
    result = metrics(recommendations, labels)
    if per_user:
        ndcg = np.full(len(labels), np.nan)
        recall = np.full(len(labels), np.nan)
        for index, (ranked, truth) in enumerate(zip(recommendations, labels, strict=True)):
            if truth:
                hits = np.isin(ranked, tuple(truth))
                ndcg[index] = hits @ DISCOUNTS / DISCOUNTS[:min(K, len(truth))].sum()
                recall[index] = hits.sum() / len(truth)
        valid = ~np.isnan(ndcg)
        assert abs(ndcg[valid].mean() - result["ndcg_at_10"]) < 1e-12
        result = {**result, "per_user_ndcg": ndcg, "per_user_recall": recall}
    return result


def tie_ranks(item_counts: np.ndarray):
    """rank[i] = position of item row i in order (popularity desc, id asc); item rows are id-ascending."""
    by_rank = np.lexsort((np.arange(len(item_counts)), -item_counts))
    rank = np.empty(len(item_counts), dtype=np.int64)
    rank[by_rank] = np.arange(len(item_counts))
    return rank, by_rank


def topk_exact(scores: np.ndarray, ranks: np.ndarray, k: int = K) -> np.ndarray:
    """Column indices of the k best per row: score desc, then smaller `ranks` first. Exact under ties."""
    users = len(scores)
    ranks = np.broadcast_to(ranks, scores.shape) if ranks.ndim == 1 else ranks
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, part, axis=1)
    cutoff = values.min(axis=1)
    tied = np.flatnonzero((scores >= cutoff[:, None]).sum(axis=1) > k)
    order = np.lexsort((np.take_along_axis(ranks, part, axis=1), -values), axis=1)
    result = np.take_along_axis(part, order, axis=1)
    for row in tied:  # boundary ties: exact full ordering of that row
        result[row] = np.lexsort((ranks[row], -scores[row]))[:k]
    assert result.shape == (users, k)
    return result


class Fitter:
    """Closed-form EASE for one fold; Gram cached on disk, inverse in a temp memmap per lambda."""

    def __init__(self, fold: Fold, matrix=None, tag: str | None = None):
        self.fold = fold
        self.matrix = fold.matrix if matrix is None else matrix
        self.tag = tag or fold.name
        CACHE.mkdir(parents=True, exist_ok=True)
        self.gram_path = CACHE / f"gram_{self.tag}.npy"
        self.work_path = CACHE / f"inverse_{self.tag}.npy"
        self.rank, self.by_rank = tie_ranks(fold.train.item_counts)
        self.fitted_lambda = None
        self.gram_seconds = None

    def build_gram(self):
        if self.gram_path.exists():
            return
        start = perf_counter()
        check_ram()
        n_items = self.matrix.shape[1]
        gram = np.lib.format.open_memmap(self.gram_path, mode="w+", dtype=np.float32, shape=(n_items, n_items), fortran_order=True)
        transpose = self.matrix.T.tocsr()
        for first in range(0, n_items, ease.GRAM_BLOCK):
            last = min(first + ease.GRAM_BLOCK, n_items)
            gram[:, first:last] = (transpose[first:last] @ self.matrix).toarray().T
        gram.flush()
        self.mean_diag = float(np.mean(np.asarray(gram.diagonal(), dtype=np.float64)))
        del gram
        self.gram_seconds = perf_counter() - start

    def fit(self, regularization: float) -> dict:
        self.build_gram()
        check_ram()
        start = perf_counter()
        info = ease.fit_inverse(self.gram_path, self.work_path, self.matrix, regularization, self.fold.train.item_counts)
        self.fitted_lambda = regularization
        info["fit_seconds"] = perf_counter() - start
        return info

    def mean_gram_diagonal(self) -> float:
        self.build_gram()
        return float(np.mean(np.asarray(np.load(self.gram_path, mmap_mode="r").diagonal(), dtype=np.float64)))

    def close(self, drop_gram: bool = False):
        self.fitted_lambda = None
        if drop_gram and self.gram_path.exists():
            try:
                self.gram_path.unlink()
            except OSError:
                pass
        if self.work_path.exists():
            try:
                self.work_path.unlink()
            except OSError:
                pass

    def topk(self, user_rows: np.ndarray, progress: str | None = None, history=None) -> np.ndarray:
        """Top-10 film IDs for the given user rows (seen films excluded)."""
        assert self.fitted_lambda is not None
        train = self.fold.train
        inverse = np.load(self.work_path, mmap_mode="r", allow_pickle=False)
        n_items = len(train.item_ids)
        out = np.empty((len(user_rows), K), dtype=np.int64)
        chunks = range(0, len(user_rows), USER_CHUNK)
        bar = tqdm(total=len(user_rows), desc=progress or "score", unit="user", leave=False, disable=progress is None)
        for first_user in chunks:
            rows = user_rows[first_user:first_user + USER_CHUNK]
            histories = (self.matrix if history is None else history)[rows].astype(np.float64)
            seen = np.zeros((len(rows), n_items), dtype=bool)
            coo = self.fold.matrix[rows].tocoo()
            seen[coo.row, coo.col] = True
            best_scores = np.full((len(rows), K), -np.inf)
            best_ranks = np.arange(n_items, n_items + K, dtype=np.int64)[None, :].repeat(len(rows), axis=0)
            for first in range(0, n_items, SCORE_BLOCK):
                last = min(first + SCORE_BLOCK, n_items)
                weights = ease.weights_from_columns(inverse, np.arange(first, last))
                block = histories @ weights
                block[seen[:, first:last]] = -np.inf
                all_scores = np.hstack((best_scores, block))
                all_ranks = np.hstack((best_ranks, np.broadcast_to(self.rank[first:last], block.shape)))
                chosen = topk_exact(all_scores, all_ranks)
                best_scores = np.take_along_axis(all_scores, chosen, axis=1)
                best_ranks = np.take_along_axis(all_ranks, chosen, axis=1)
            assert best_ranks.max() < n_items and np.isfinite(best_scores).all()
            out[first_user:first_user + len(rows)] = train.item_ids[self.by_rank[best_ranks]]
            bar.update(len(rows))
        bar.close()
        del inverse
        return out
