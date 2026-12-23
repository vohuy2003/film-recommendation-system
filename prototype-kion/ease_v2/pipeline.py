"""Spec -> (training matrix, history matrix) builders shared by phases 3-7 and the final retrain."""
from __future__ import annotations
import numpy as np
import engine as E


_DUR = {}


def pct_variant(pairs, name):
    """(weights, keep) of a phase-3 variant (weights multiply the decay weights)."""
    import phase3
    if "dur" not in _DUR:
        _DUR["dur"] = phase3.load_dur()
    return phase3.variants(pairs, _DUR["dur"])[name]


def build_XH(pairs, base: dict):
    """base: {h, wmin, win, train(bool), hist(bool)} (+ optional phase-3/4 keys: pct, pct_use, g, m)."""
    w = E.decay_weights(pairs.age, base.get("h"), base.get("wmin", 0.0))
    keep = None if base.get("win") is None else (pairs.age < base["win"])
    hist_w = None
    if base.get("pct"):
        pw, pk = pct_variant(pairs, base["pct"])
        if base.get("pct_use", "train") in ("train", "both"):
            w = w * pw
            keep = pk if keep is None else (keep & pk if pk is not None else keep)
        if base.get("pct_use", "train") in ("hist", "both"):
            hist_w = (pw, pk)
    X = pairs.matrix(w if base.get("train", True) else None, keep)
    if base.get("g"):
        ulen = np.maximum(np.asarray(X.getnnz(axis=1), dtype=np.float64), 1)
        X = X.multiply((1.0 / ulen ** base["g"])[:, None]).tocsr().astype(np.float32)
    if base.get("m"):
        import scipy.sparse as sp
        X = (X @ sp.diags((pairs.fold.train.item_counts >= base["m"]).astype(np.float32))).tocsr()
    if base.get("hist", False):
        H = pairs.matrix(E.decay_weights(pairs.age, base.get("h"), base.get("wmin", 0.0)))
    elif hist_w is not None:
        H = pairs.matrix(hist_w[0], hist_w[1])
    else:
        H = pairs.fold.matrix
    return X, H


# ------------------------------------------------------------------ current-best materialisation -------
import json
from pathlib import Path

import core
import runner as R
from data import OUT


def ridge_weights(p_path: Path, M, out_path: Path):
    """out = P @ M  (P symmetric inverse file; M sparse past->future co-occurrence), column blocks."""
    n = M.shape[1]
    P = np.load(p_path, mmap_mode="r", allow_pickle=False)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, n), fortran_order=True)
    Mc = M.tocsc()
    for first in range(0, n, 1024):
        blk = Mc[:, first:first + 1024].toarray().astype(np.float32)
        out[:, first:first + 1024] = np.asarray(P) @ blk
    out.flush()
    del out, P


def lam_for(spec_part: dict, md: float, mode: str) -> float:
    return round(spec_part["lam_rel"] * md, 3) if mode == "rel" else float(spec_part["lam_abs"])


def materialize(spec: dict, fold, pairs, tag: str, lam_mode: str = "rel"):
    """Build the score weights for `spec` on `fold` -> dict(w=path, H=history matrix, info).
    spec = {"base": {h,wmin,win,train,hist,lam_rel,lam_abs}, "future": None | {delta,lam_rel,lam_abs,mix}}
    lam_mode 'rel': lambda = lam_rel * mean Gram diagonal (fold-B transfer); 'abs': stored absolute lambda.
    """
    base = spec["base"]
    X, H = build_XH(pairs, base)
    gram = R.GramCache(fold, f"mat_{tag}", X)
    md = gram.ensure()
    lam = lam_for(base, md, lam_mode)
    alpha, xi = base.get("alpha", 0.0), base.get("xi", 0.0)
    gdiag = np.maximum(np.asarray(np.load(gram.path, mmap_mode="r").diagonal(), dtype=np.float64), 1e-9)
    lv = lam * (gdiag / gdiag.mean()) ** alpha
    gamma = "ease" if not xi else (lambda d, xi=xi, lv=lv: np.maximum(lv, (1 - xi) / d))
    w_e, info = R.fit_weights(fold, gram, lv, gamma=gamma, tag=f"Wm_{tag}_e")
    gram.drop()
    out = {"H": H, "lam_base": lam, "info": info,
           "col_scale": E.popularity_pow(fold.train.item_counts, spec["beta"]) if spec.get("beta") else None}
    fut = spec.get("future")
    if not fut or fut["mix"] == 0:
        out["w"] = w_e
        return out
    Xp = pairs.matrix(None, pairs.age >= fut["delta"])
    Xf = pairs.matrix(None, pairs.age < fut["delta"])
    M = (Xp.T @ Xf).tocsr()
    g2 = R.GramCache(fold, f"mat_{tag}_f", Xp)
    md2 = g2.ensure()
    lam2 = lam_for(fut, md2, lam_mode)
    p_path = E.CACHE / f"P_{tag}_{fold.name}.npy"
    E.fit_P(g2.path, p_path, Xp, np.full(Xp.shape[1], lam2))
    g2.drop()
    w_f = E.CACHE / f"Wm_{tag}_f_{fold.name}.npy"
    ridge_weights(p_path, M, w_f)
    p_path.unlink()
    users = np.arange(0, len(fold.train.user_ids), 40)  # fixed spread sample for the score scale
    s_e = E.score_scale(w_e, fold, H, users)
    s_f = E.score_scale(w_f, fold, H, users)
    a = fut["mix"]
    w_m = E.CACHE / f"Wm_{tag}_m_{fold.name}.npy"
    E.blend_weights([(w_f, a / s_f)] + ([(w_e, (1 - a) / s_e)] if a < 1 else []), w_m)
    out.update(w=w_m, lam_future=lam2, s_e=s_e, s_f=s_f)
    return out
