"""Generalised EASE engine for phases 2-7 (validation) and the final retrain.

Framework (docs/KE_HOACH...): X (weighted) -> G = X'X -> P = (G + diag(lam_i))^-1 -> W = -P diag(gamma).
Score of an unseen item j for user u = (H_u W)_j, H_u = (possibly weighted) history row.
Standard EASE: gamma_j = 1/P_jj  (B = I - P diag(gamma) has zero diagonal; identity part only touches seen items).
Nothing existing is modified; everything is written under results/ease_v2/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import ease  # noqa: E402
from data import OUT  # noqa: E402
from lightgcn_data import COHORT_SEED, K  # noqa: E402

CACHE = OUT / "cache"
POTRF, POTRI = ease.POTRF, ease.POTRI
USER_CHUNK = 8192
SCORE_BLOCK = 384


def wait_ram(need_mib=450, need_swap_mib=1500, max_wait=3600):
    """Wait (instead of failing) until the box has some free memory again."""
    start = time.time()
    while True:
        state = ease.memory()
        if state["system_available_ram_mib"] >= need_mib and state["system_free_swap_mib"] >= need_swap_mib:
            return state
        if time.time() - start > max_wait:
            raise MemoryError(f"RAM stayed low for {max_wait}s: {state}")
        time.sleep(20)


# ------------------------------------------------------------------------------ pair table ----------
class Pairs:
    """Per-edge attributes aligned with fold.train edge order (user row asc, item row asc)."""

    def __init__(self, frame: pd.DataFrame, fold, cutoff: str, extra: pd.DataFrame | None = None):
        train = fold.train
        ev = frame.loc[frame.last_watch_dt.lt(pd.Timestamp(cutoff)), ["user_id", "item_id", "last_watch_dt", "watched_pct", "row"]]
        order = np.lexsort((ev.item_id.to_numpy(), ev.user_id.to_numpy()))
        ev = ev.iloc[order]
        assert np.array_equal(ev.user_id.to_numpy(), train.user_ids[train.user_rows])
        assert np.array_equal(ev.item_id.to_numpy(), train.item_ids[train.item_rows])
        self.fold = fold
        self.cutoff = pd.Timestamp(cutoff)
        self.age = ((self.cutoff - ev.last_watch_dt).dt.days.to_numpy() - 1).astype(np.float32)  # 0 = last day
        self.pct = ev.watched_pct.to_numpy().astype(np.float32)
        self.row = ev.row.to_numpy()
        self.n_users, self.n_items = len(train.user_ids), len(train.item_ids)

    def matrix(self, weights=None, keep=None) -> csr_matrix:
        train = self.fold.train
        data = np.ones(train.item_rows.size, dtype=np.float32) if weights is None else weights.astype(np.float32)
        indices, indptr = train.item_rows, train.user_indptr
        mat = csr_matrix((data, indices, indptr), shape=(self.n_users, self.n_items))
        if keep is not None:
            mat = mat.multiply(csr_matrix((keep.astype(np.float32), indices, indptr), shape=mat.shape)).tocsr()
            mat.eliminate_zeros()
        return mat


def decay_weights(age, h, wmin):
    if h is None or np.isinf(h):
        return np.ones_like(age, dtype=np.float32)
    return np.maximum(wmin, 0.5 ** (age / h)).astype(np.float32)


# ------------------------------------------------------------------------------ gram / fit ---------
def build_gram_file(X: csr_matrix, path: Path):
    wait_ram()
    n = X.shape[1]
    gram = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, n), fortran_order=True)
    transpose = X.T.tocsr()
    for first in range(0, n, ease.GRAM_BLOCK):
        last = min(first + ease.GRAM_BLOCK, n)
        gram[:, first:last] = (transpose[first:last] @ X).toarray().T
    gram.flush()
    mean_diag = float(np.mean(np.asarray(gram.diagonal(), dtype=np.float64)))
    del gram
    return mean_diag


def _check_columns(factor, X64, lam_vec, columns):
    """Float64 iterative-refinement reference for a few inverse columns (weighted-X version of ease.sampled_reference)."""
    n = X64.shape[1]
    rhs = np.zeros((n, len(columns)))
    rhs[columns, np.arange(len(columns))] = 1

    def solve(values):
        sol, info = ease.POTRS(factor, np.array(values, dtype=np.float32, order="F"), lower=1, overwrite_b=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"potrs info={info}")
        return sol.astype(np.float64)

    sol = solve(rhs)
    for _ in range(3):
        sol += solve(rhs - (X64.T @ (X64 @ sol) + lam_vec[:, None] * sol))
    err = float(np.max(np.abs(rhs - (X64.T @ (X64 @ sol) + lam_vec[:, None] * sol))))
    if err > 1e-7 or not np.isfinite(err):
        raise np.linalg.LinAlgError(f"refinement residual {err}")
    return sol


def fit_P(gram_path: Path, work_path: Path, X: csr_matrix, lam_vec: np.ndarray) -> dict:
    """work_path <- full symmetric P = (G + diag(lam_vec))^-1 (float32, Fortran order)."""
    wait_ram(650)
    start = perf_counter()
    n = X.shape[1]
    gram = np.load(gram_path, mmap_mode="r", allow_pickle=False)
    work = np.lib.format.open_memmap(work_path, mode="w+", dtype=np.float32, shape=(n, n), fortran_order=True)
    for first in range(0, n, 1024):
        work[:, first:first + 1024] = gram[:, first:first + 1024]
    del gram
    idx = np.arange(n)
    work[idx, idx] = work[idx, idx] + lam_vec.astype(np.float32)
    factor, info = POTRF(work, lower=1, clean=0, overwrite_a=1)
    ease.require_inplace(factor, work, info, "spotrf")
    columns = np.unique(np.r_[np.argmax(np.diag(work)), np.random.default_rng(COHORT_SEED).choice(n, 3, replace=False)])
    X64 = X.astype(np.float64)
    reference = _check_columns(factor, X64, lam_vec.astype(np.float64), columns)
    inverse, info = POTRI(factor, lower=1, overwrite_c=1)
    ease.require_inplace(inverse, work, info, "spotri")
    actual = ease.inverse_columns(inverse, columns)
    ref_diag = reference[columns, np.arange(len(columns))]
    act_diag = actual[columns, np.arange(len(columns))]
    weight_error = float(np.max(np.abs(actual / act_diag - reference / ref_diag)))
    if not np.isfinite(weight_error) or weight_error > 5e-4:
        raise np.linalg.LinAlgError(f"sampled coefficient error too large: {weight_error}")
    # symmetrise: upper block <- transpose of lower block
    step = 1024
    for i0 in range(0, n, step):
        for j0 in range(i0 + step, n, step):
            i1, j1 = min(i0 + step, n), min(j0 + step, n)
            work[i0:i1, j0:j1] = work[j0:j1, i0:i1].T
    for i0 in range(0, n, step):  # diagonal blocks: mirror strict lower part
        i1 = min(i0 + step, n)
        blk = np.array(work[i0:i1, i0:i1])
        blk = np.tril(blk) + np.tril(blk, -1).T
        work[i0:i1, i0:i1] = blk
    work.flush()
    del work
    return {"fit_seconds": perf_counter() - start, "weights_max_abs_difference": weight_error}


def make_weights(work_path: Path, gamma="ease", xi: float = 0.0):
    """In place: W[:, j] = -P[:, j] * gamma_j.  gamma 'ease' = 1/P_jj. Returns gamma used."""
    n = np.load(work_path, mmap_mode="r").shape[0]
    work = np.load(work_path, mmap_mode="r+", allow_pickle=False)
    diag = np.asarray(work.diagonal(), dtype=np.float64)
    if gamma == "ease":
        g = 1.0 / diag
    elif callable(gamma):
        g = gamma(diag)
    elif isinstance(gamma, np.ndarray):
        g = gamma
    else:
        raise ValueError(gamma)
    for first in range(0, n, 512):
        work[:, first:first + 512] = (-work[:, first:first + 512] * g[first:first + 512]).astype(np.float32)
    work.flush()
    del work
    return g, diag


def popularity_pow(item_counts, beta):
    return (np.maximum(item_counts, 1).astype(np.float64)) ** (-beta)


# ------------------------------------------------------------------------------ scoring ------------
def score_topn(wpath: Path, fold, hist: csr_matrix, user_rows: np.ndarray, rank, by_rank, n: int = K,
               col_scale=None, dense_out: bool = False, progress=None, hot=None):
    """Top-n film IDs (and scores) per user; seen films (fold.matrix) excluded; ties by popularity rank.

    hot: optional callable(scores_block (users x block), first, last) -> scores_block  (post-processing)
    dense_out: also return the dense (users x items) float32 score matrix with seen = -inf.
    """
    train = fold.train
    n_items = len(train.item_ids)
    W = np.load(wpath, mmap_mode="r", allow_pickle=False)
    ids = np.empty((len(user_rows), n), dtype=np.int64)
    vals = np.empty((len(user_rows), n), dtype=np.float64)
    dense = np.empty((len(user_rows), n_items), dtype=np.float32) if dense_out else None
    bar = tqdm(total=len(user_rows), desc=progress or "score", unit="user", leave=False, disable=progress is None)
    for first_user in range(0, len(user_rows), USER_CHUNK):
        rows = user_rows[first_user:first_user + USER_CHUNK]
        H = hist[rows].astype(np.float64)
        seen = np.zeros((len(rows), n_items), dtype=bool)
        coo = fold.matrix[rows].tocoo()
        seen[coo.row, coo.col] = True
        best_scores = np.full((len(rows), n), -np.inf)
        best_ranks = np.arange(n_items, n_items + n, dtype=np.int64)[None, :].repeat(len(rows), axis=0)
        for first in range(0, n_items, SCORE_BLOCK):
            last = min(first + SCORE_BLOCK, n_items)
            block = H @ np.asarray(W[:, first:last], dtype=np.float64)
            if col_scale is not None:
                block = block * col_scale[first:last]
            block[seen[:, first:last]] = -np.inf
            if dense_out:
                dense[first_user:first_user + len(rows), first:last] = block
            all_scores = np.hstack((best_scores, block))
            all_ranks = np.hstack((best_ranks, np.broadcast_to(rank[first:last], block.shape)))
            chosen = core.topk_exact(all_scores, all_ranks, n)
            best_scores = np.take_along_axis(all_scores, chosen, axis=1)
            best_ranks = np.take_along_axis(all_ranks, chosen, axis=1)
        assert best_ranks.max() < n_items and np.isfinite(best_scores).all()
        ids[first_user:first_user + len(rows)] = train.item_ids[by_rank[best_ranks]]
        vals[first_user:first_user + len(rows)] = best_scores
        bar.update(len(rows))
    bar.close()
    del W
    return (ids, vals, dense) if dense_out else (ids, vals)


def evaluate(fold, hist, wpath, cohorts=("val3k", "val_full"), col_scale=None, tag=None):
    """Score named cohorts; returns {cohort: metrics dict incl per_user_ndcg}."""
    rank, by_rank = core.tie_ranks(fold.train.item_counts)
    out = {}
    for name in cohorts:
        coh = fold.cohorts[name]
        ids, _ = score_topn(wpath, fold, hist, coh.user_rows, rank, by_rank, K, col_scale=col_scale,
                            progress=f"{fold.name}/{name} {tag or ''}" if name != "val3k" else None)
        out[name] = core.score(ids, coh.labels, per_user=True)
    return out


def paired_ci(a: np.ndarray, b: np.ndarray, reps=2000, seed=0):
    """Bootstrap 95% CI of mean(a-b) over users with both defined (paired by user)."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = (a - b)[ok]
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        means[i] = d[rng.integers(0, len(d), len(d))].mean()
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------------------------ dense / blends ------
def dense_chunks(wpath: Path, fold, hist: csr_matrix, user_rows: np.ndarray, chunk: int = 2048, block: int = 768):
    """Yield (start, dense float32 scores (chunk x items), seen -> -inf) for the given users."""
    n_items = len(fold.train.item_ids)
    W = np.load(wpath, mmap_mode="r", allow_pickle=False)
    for first_user in range(0, len(user_rows), chunk):
        rows = user_rows[first_user:first_user + chunk]
        H = hist[rows].astype(np.float64)
        S = np.empty((len(rows), n_items), dtype=np.float32)
        for first in range(0, n_items, block):
            last = min(first + block, n_items)
            S[:, first:last] = H @ np.asarray(W[:, first:last], dtype=np.float64)
        coo = fold.matrix[rows].tocoo()
        S[coo.row, coo.col] = -np.inf
        yield first_user, S
    del W


def topn_from_dense(S: np.ndarray, rank, by_rank, item_ids, n: int = K):
    """Exact top-n (score desc, popularity rank asc) from a dense chunk; returns (ids, scores)."""
    chosen = core.topk_exact(S, rank, n)
    return item_ids[chosen], np.take_along_axis(S, chosen, axis=1)


def blend_weights(parts, out_path: Path):
    """out = sum(coef * W_k) for parts = [(path, coef), ...] (column blocks; float32 file)."""
    ws = [(np.load(p, mmap_mode="r", allow_pickle=False), c) for p, c in parts]
    n = ws[0][0].shape[0]
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, n), fortran_order=True)
    for first in range(0, n, 512):
        acc = None
        for w, c in ws:
            blk = np.asarray(w[:, first:first + 512], dtype=np.float32) * np.float32(c)
            acc = blk if acc is None else acc + blk
        out[:, first:first + 512] = acc
    out.flush()
    del out, ws


def score_scale(wpath: Path, fold, hist, user_rows: np.ndarray, sample=1500, seed=0):
    """Mean best-item score on a fixed user sample: puts differently scaled components on one scale."""
    rows = np.sort(np.random.default_rng(seed).choice(user_rows, min(sample, len(user_rows)), replace=False))
    rank, by_rank = core.tie_ranks(fold.train.item_counts)
    _, vals = score_topn(wpath, fold, hist, rows, rank, by_rank, 1)
    return float(vals.mean())
